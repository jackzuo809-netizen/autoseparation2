//! 授权客户端:程序在别人服务器上运行时,定期向授权服务器换取「通行证」。
//!
//! - 通行证由授权服务器用私钥签名,程序里只编入公钥,别人伪造不了。
//! - 通行证写明产品、实例、有效期;过期前自动续期,断网时能撑到过期为止。
//! - 每次续期都会换一个新的续期令牌,整份数据拷到另一台机器上,两边只有一边能继续续期。
//! - 有效期按收到通行证时的本机时间往后算,本机时钟不准也不影响;时钟被调回会被发现。
//!
//! 用法:
//! ```ignore
//! let lic = License::new(Settings::from_env("colors", PUBLIC_KEY, "data/license.json")?)?;
//! lic.ensure()?;           // 需要时联网续期
//! lic.status().is_ok();    // 只看本地,不联网,开销很小
//! ```

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 签名内容的前缀,避免同一把私钥签的其他东西被当成通行证
const DOMAIN: &[u8] = b"kt-license-v1\n";
/// 允许的时钟误差(秒)
const SKEW: u64 = 300;

// ------------------------------------------------------------------ 通行证

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub v: u32,
    pub license: i64,
    pub customer: String,
    pub product: String,
    pub instance: String,
    pub issued_at: u64,
    pub expires_at: u64,
}

impl Ticket {
    pub fn lifetime(&self) -> u64 {
        self.expires_at.saturating_sub(self.issued_at)
    }
}

/// 授权服务器用:签发通行证,格式为 base64(内容).base64(签名)
pub fn sign(ticket: &Ticket, key: &SigningKey) -> String {
    let body = serde_json::to_vec(ticket).expect("ticket serializes");
    let sig = key.sign(&[DOMAIN, &body].concat());
    format!("{}.{}", B64.encode(&body), B64.encode(sig.to_bytes()))
}

/// 验证签名并取出内容(不检查有效期)
pub fn verify(token: &str, key: &VerifyingKey) -> Result<Ticket, Error> {
    let bad = || Error::Invalid("通行证格式不对".into());
    let (body, sig) = token.split_once('.').ok_or_else(bad)?;
    let body = B64.decode(body).map_err(|_| bad())?;
    let sig: [u8; 64] = B64.decode(sig).ok().and_then(|s| s.try_into().ok()).ok_or_else(bad)?;
    key.verify(&[DOMAIN, &body].concat(), &Signature::from_bytes(&sig))
        .map_err(|_| Error::Invalid("通行证签名不对".into()))?;
    let ticket: Ticket = serde_json::from_slice(&body).map_err(|_| bad())?;
    if ticket.v != 1 {
        return Err(Error::Invalid("通行证版本不支持".into()));
    }
    Ok(ticket)
}

pub fn public_key(b64: &str) -> Result<VerifyingKey, Error> {
    let bytes: [u8; 32] = B64
        .decode(b64.trim())
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| Error::NotConfigured("公钥格式不对".into()))?;
    VerifyingKey::from_bytes(&bytes).map_err(|_| Error::NotConfigured("公钥格式不对".into()))
}

pub fn encode_key(bytes: &[u8]) -> String {
    B64.encode(bytes)
}

// ------------------------------------------------------------------ 错误

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 缺少授权码、服务器地址等配置
    NotConfigured(String),
    /// 授权服务器拒绝(code 见授权服务器 API)
    Rejected { code: String, message: String },
    /// 连不上授权服务器
    Network(String),
    /// 通行证被篡改或不属于本程序
    Invalid(String),
    /// 通行证已过期,且没能续期
    Expired,
    /// 本机时间被调回
    ClockRollback,
    /// 读写授权状态文件失败
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotConfigured(m) => write!(f, "授权未配置:{m}"),
            Error::Rejected { message, .. } => write!(f, "授权被拒绝:{message}"),
            Error::Network(m) => write!(f, "连不上授权服务器:{m}"),
            Error::Invalid(m) => write!(f, "授权无效:{m}"),
            Error::Expired => write!(f, "授权已过期,且没能连上授权服务器续期"),
            Error::ClockRollback => write!(f, "系统时间被调回,请改回正确时间并联网续期"),
            Error::Io(m) => write!(f, "授权状态文件读写失败:{m}"),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    pub fn code(&self) -> &str {
        match self {
            Error::NotConfigured(_) => "license_not_configured",
            Error::Rejected { code, .. } => code,
            Error::Network(_) => "license_server_unreachable",
            Error::Invalid(_) => "license_invalid",
            Error::Expired => "license_expired",
            Error::ClockRollback => "license_clock_rollback",
            Error::Io(_) => "license_state_io",
        }
    }
}

// ------------------------------------------------------------------ 授权服务器接口

#[derive(Serialize, Deserialize, Debug)]
pub struct ActivateRequest {
    pub license_key: String,
    pub product: String,
    #[serde(default)]
    pub hostname: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct RenewRequest {
    pub instance: String,
    pub token: String,
    pub product: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Grant {
    pub instance: String,
    pub token: String,
    pub ticket: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
}

/// 续期时遇到这些错误,说明本地实例已作废,用授权码重新激活
const REACTIVATE: &[&str] = &["instance_unknown", "instance_conflict"];

// ------------------------------------------------------------------ 客户端

#[derive(Clone, Debug)]
pub struct Settings {
    /// 授权服务器地址,如 https://license.example.com
    pub server: String,
    /// 授权码;已激活过、状态文件还在时可以不填
    pub key: Option<String>,
    pub product: String,
    /// 编译时写入的公钥(base64)
    pub public_key: String,
    /// 保存实例、续期令牌和通行证的文件,需要放在持久卷里
    pub state_path: PathBuf,
    /// 把状态文件绑定到这台电脑:拷到别的电脑上不认,要重新激活(占机器名额)。
    /// 适合直接装在电脑上的程序;Docker 容器的主机名每次重建都会变,不要打开。
    pub bind_machine: bool,
}

impl Settings {
    /// 从环境变量读取:LICENSE_SERVER、LICENSE_KEY、LICENSE_STATE
    pub fn from_env(product: &str, public_key: &str, default_state: impl Into<PathBuf>) -> Result<Self, Error> {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let server = var("LICENSE_SERVER").ok_or_else(|| Error::NotConfigured("请设置 LICENSE_SERVER".into()))?;
        Ok(Settings {
            server: server.trim_end_matches('/').to_string(),
            key: var("LICENSE_KEY"),
            product: product.into(),
            public_key: public_key.into(),
            state_path: var("LICENSE_STATE").map(PathBuf::from).unwrap_or_else(|| default_state.into()),
            bind_machine: false,
        })
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct State {
    instance: String,
    token: String,
    ticket: String,
    /// 收到通行证时的本机时间
    received_at: u64,
    /// 最近一次检查时的本机时间,用来发现时钟被调回
    last_seen: u64,
    /// 激活时的电脑标识(只在 bind_machine 时填写)
    #[serde(default)]
    machine: String,
}

struct Live {
    ticket: Ticket,
    deadline: Instant,
    renew_after: Instant,
}

struct Inner {
    state: Option<State>,
    live: Option<Live>,
    error: Option<Error>,
}

pub struct License {
    settings: Settings,
    key: VerifyingKey,
    agent: ureq::Agent,
    inner: Mutex<Inner>,
    /// 保证同一时间只有一个续期请求
    sync: Mutex<()>,
}

fn wall() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl License {
    pub fn new(settings: Settings) -> Result<Self, Error> {
        let key = public_key(&settings.public_key)?;
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(20)))
            .http_status_as_error(false)
            .user_agent(format!("license-client/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        let mut inner = Inner { state: None, live: None, error: None };
        let foreign = |s: &State| settings.bind_machine && !s.machine.is_empty() && s.machine != machine_id();
        if let Some(state) = load_state(&settings.state_path) {
            if foreign(&state) {
                // 从别的电脑拷过来的:当作没激活过,要用授权码重新激活
                inner.error = Some(Error::Invalid("授权文件是在另一台电脑上激活的".into()));
                return Ok(License { settings, key, agent, inner: Mutex::new(inner), sync: Mutex::new(()) });
            }
            match live(&state, &key, &settings.product) {
                Ok(l) => {
                    inner.live = Some(l);
                    inner.state = Some(state);
                }
                // 不是这把公钥 / 这个产品签的:当作没激活过
                Err(e @ Error::Invalid(_)) => inner.error = Some(e),
                // 过期或时钟被调回:续期令牌还能用,联网续期即可恢复
                Err(e) => {
                    inner.error = Some(e);
                    inner.state = Some(state);
                }
            }
        }
        Ok(License { settings, key, agent, inner: Mutex::new(inner), sync: Mutex::new(()) })
    }

    /// 只看本地,不联网
    pub fn status(&self) -> Result<Ticket, Error> {
        let inner = self.inner.lock().unwrap();
        match &inner.live {
            Some(l) if Instant::now() < l.deadline => Ok(l.ticket.clone()),
            Some(_) => Err(inner.error.clone().unwrap_or(Error::Expired)),
            None => Err(inner.error.clone().unwrap_or_else(|| Error::NotConfigured("尚未激活".into()))),
        }
    }

    /// 剩余有效时间
    pub fn remaining(&self) -> Option<Duration> {
        let inner = self.inner.lock().unwrap();
        inner.live.as_ref().map(|l| l.deadline.saturating_duration_since(Instant::now()))
    }

    /// 需要时联网续期。续期失败但通行证还没过期时仍返回成功,并记下错误。
    pub fn ensure(&self) -> Result<Ticket, Error> {
        let _guard = self.sync.lock().unwrap();
        let due = {
            let inner = self.inner.lock().unwrap();
            inner.live.as_ref().is_none_or(|l| Instant::now() >= l.renew_after)
        };
        if due {
            if let Err(e) = self.sync() {
                self.inner.lock().unwrap().error = Some(e.clone());
                return self.status().map_err(|_| e);
            }
        }
        self.touch();
        self.status()
    }

    /// 立即联网续期(不管是否到时间)
    pub fn refresh(&self) -> Result<Ticket, Error> {
        let _guard = self.sync.lock().unwrap();
        if let Err(e) = self.sync() {
            self.inner.lock().unwrap().error = Some(e.clone());
            return Err(e);
        }
        self.status()
    }

    /// 最近一次续期失败的原因(通行证仍有效时也会保留,便于报警)
    pub fn last_error(&self) -> Option<Error> {
        self.inner.lock().unwrap().error.clone()
    }

    fn sync(&self) -> Result<(), Error> {
        let state = self.inner.lock().unwrap().state.clone();
        let grant = match state {
            Some(s) => match self.renew(&s) {
                Err(Error::Rejected { code, .. }) if REACTIVATE.contains(&code.as_str()) => {
                    self.inner.lock().unwrap().state = None;
                    let _ = std::fs::remove_file(&self.settings.state_path);
                    self.activate()?
                }
                other => other?,
            },
            None => self.activate()?,
        };
        let now = wall();
        let machine = if self.settings.bind_machine { machine_id() } else { String::new() };
        let state = State { instance: grant.instance, token: grant.token, ticket: grant.ticket, received_at: now, last_seen: now, machine };
        let l = live(&state, &self.key, &self.settings.product)?;
        save_state(&self.settings.state_path, &state)?;
        let mut inner = self.inner.lock().unwrap();
        inner.state = Some(state);
        inner.live = Some(l);
        inner.error = None;
        Ok(())
    }

    fn activate(&self) -> Result<Grant, Error> {
        let key = self.settings.key.clone().ok_or_else(|| Error::NotConfigured("请设置 LICENSE_KEY(授权码)".into()))?;
        self.post("/v1/activate", &ActivateRequest { license_key: key, product: self.settings.product.clone(), hostname: hostname() })
    }

    fn renew(&self, s: &State) -> Result<Grant, Error> {
        self.post("/v1/renew", &RenewRequest { instance: s.instance.clone(), token: s.token.clone(), product: self.settings.product.clone() })
    }

    fn post<T: Serialize>(&self, path: &str, body: &T) -> Result<Grant, Error> {
        let url = format!("{}{path}", self.settings.server);
        let mut resp = self.agent.post(&url).send_json(body).map_err(|e| Error::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        let body = resp.body_mut().with_config().limit(64 * 1024);
        if status == 200 {
            return body.read_json::<Grant>().map_err(|e| Error::Network(format!("响应格式不对:{e}")));
        }
        match body.read_json::<ErrorBody>() {
            Ok(e) => Err(Error::Rejected { code: e.code, message: e.message }),
            Err(_) => Err(Error::Network(format!("授权服务器返回 HTTP {status}"))),
        }
    }

    /// 记录本机时间,时钟被调回时下次启动能发现
    fn touch(&self) {
        let mut inner = self.inner.lock().unwrap();
        let now = wall();
        if let Some(s) = inner.state.as_mut() {
            if now > s.last_seen + 60 {
                s.last_seen = now;
                let s = s.clone();
                drop(inner);
                let _ = save_state(&self.settings.state_path, &s);
            }
        }
    }
}

fn live(state: &State, key: &VerifyingKey, product: &str) -> Result<Live, Error> {
    let ticket = verify(&state.ticket, key)?;
    if ticket.product != product {
        return Err(Error::Invalid(format!("通行证属于 {},不是 {product}", ticket.product)));
    }
    if ticket.instance != state.instance {
        return Err(Error::Invalid("通行证和实例不匹配".into()));
    }
    let now = wall();
    if now + SKEW < state.received_at || now + SKEW < state.last_seen {
        return Err(Error::ClockRollback);
    }
    let lifetime = ticket.lifetime();
    let age = now.saturating_sub(state.received_at);
    if age >= lifetime {
        return Err(Error::Expired);
    }
    let start = Instant::now();
    let renew_every = (lifetime / 6).max(60);
    Ok(Live {
        deadline: start + Duration::from_secs(lifetime - age),
        renew_after: start + Duration::from_secs(renew_every.saturating_sub(age)),
        ticket,
    })
}

fn load_state(path: &Path) -> Option<State> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn save_state(path: &Path, state: &State) -> Result<(), Error> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    // 先写临时文件再改名,多个进程同时写也不会写坏
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec(state).unwrap()).map_err(io)?;
    std::fs::rename(&tmp, path).map_err(io)
}

/// 电脑标识:Linux 用 /etc/machine-id,其他系统用主机名(Windows 为计算机名)
fn machine_id() -> String {
    std::fs::read_to_string("/etc/machine-id").map(|s| s.trim().to_string()).ok().filter(|s| !s.is_empty()).unwrap_or_else(hostname)
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::env::var("COMPUTERNAME").ok()) // Windows
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .map(|h| h.trim().chars().take(128).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod bind_tests {
    use super::*;

    #[test]
    fn state_from_another_machine_is_ignored_when_bound() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let now = wall();
        let t = Ticket { v: 1, license: 1, customer: "c".into(), product: "p".into(), instance: "i".into(), issued_at: now, expires_at: now + 3600 };
        let dir = std::env::temp_dir().join(format!("license-bind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.json");
        let st = State { instance: "i".into(), token: "x".into(), ticket: sign(&t, &sk), received_at: now, last_seen: now, machine: "other-pc".into() };
        save_state(&path, &st).unwrap();
        let settings = |bind| Settings {
            server: "http://127.0.0.1:1".into(),
            key: None,
            product: "p".into(),
            public_key: encode_key(sk.verifying_key().as_bytes()),
            state_path: path.clone(),
            bind_machine: bind,
        };
        assert!(License::new(settings(false)).unwrap().status().is_ok());
        assert!(License::new(settings(true)).unwrap().status().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (SigningKey, VerifyingKey) {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        (sk, vk)
    }

    fn ticket(lifetime: u64) -> Ticket {
        let now = wall();
        Ticket { v: 1, license: 1, customer: "c".into(), product: "colors".into(), instance: "i".into(), issued_at: now, expires_at: now + lifetime }
    }

    #[test]
    fn signed_ticket_round_trips_and_rejects_tampering() {
        let (sk, vk) = pair();
        let token = sign(&ticket(3600), &sk);
        assert_eq!(verify(&token, &vk).unwrap().product, "colors");

        let (body, sig) = token.split_once('.').unwrap();
        let mut forged: Ticket = serde_json::from_slice(&B64.decode(body).unwrap()).unwrap();
        forged.expires_at += 86400 * 365;
        let forged = format!("{}.{sig}", B64.encode(serde_json::to_vec(&forged).unwrap()));
        assert!(matches!(verify(&forged, &vk), Err(Error::Invalid(_))));

        let other = SigningKey::from_bytes(&[8u8; 32]).verifying_key();
        assert!(matches!(verify(&token, &other), Err(Error::Invalid(_))));
    }

    #[test]
    fn lifetime_counts_from_local_receipt_and_detects_rollback() {
        let (sk, vk) = pair();
        let mut t = ticket(3600);
        // 服务器时钟比本机快一天也不影响
        t.issued_at += 86400;
        t.expires_at += 86400;
        let now = wall();
        let mut s = State { instance: "i".into(), token: "x".into(), ticket: sign(&t, &sk), received_at: now - 100, last_seen: now, machine: String::new() };
        let l = live(&s, &vk, "colors").unwrap();
        assert!(l.deadline > Instant::now() + Duration::from_secs(3400));
        assert!(matches!(live(&s, &vk, "autoseparation"), Err(Error::Invalid(_))));

        s.received_at = now - 3600;
        assert_eq!(live(&s, &vk, "colors").err(), Some(Error::Expired));

        s.received_at = now;
        s.last_seen = now + 3 * 86400;
        assert_eq!(live(&s, &vk, "colors").err(), Some(Error::ClockRollback));
    }
}
