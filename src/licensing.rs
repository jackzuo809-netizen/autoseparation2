//! 授权校验。只有用 `--features license` 编译的版本(交给别人部署的)才检查,自用版本不受影响。
//!
//! 运行时环境变量:LICENSE_SERVER(授权服务器)、LICENSE_KEY(授权码)、
//! LICENSE_STATE(授权状态文件,默认 license.json,Docker 里要放在持久卷)。

#[cfg(feature = "license")]
pub fn require() -> anyhow::Result<()> {
    use license_client::{License, Settings};
    let settings = Settings::from_env("autoseparation", env!("LICENSE_PUBLIC_KEY"), "license.json")?;
    let license = License::new(settings)?;
    license.ensure()?;
    if let Some(e) = license.last_error() {
        // 续期失败但通行证还没过期:先提醒,不影响这次使用
        eprintln!("提醒:{e}");
    }
    Ok(())
}

#[cfg(not(feature = "license"))]
pub fn require() -> anyhow::Result<()> {
    Ok(())
}
