//! 色版矢量化(无缝版):
//! 1. 每版二值化 + 边缘平滑 + 去碎点/补小洞;
//! 2. 按"该像素上有哪些版"(版的组合)把画面切成互不重叠的区域;
//! 3. 交给 vtracer 的 mosaic 模式:区域边界图中每条边界只拟合一次,相邻区域共用同一条曲线;
//! 4. 每版 = 含有该版的所有区域拼成的一条复合路径。
//!
//! 因此相邻两版的边界完全重合(不露白、不错位),下层压在上层下面的部分(trap)按栅格原样保留。

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{bail, Result};
use rayon::prelude::*;
use visioncortex::{Color, PointF64};
use vtracer::fitter::FittedGeom;
use vtracer::ir::Paint;
use vtracer::mosaic::{BoundaryGraph, LabelMap, SegmentFitter, SplineSegmentFitter, OUTSIDE};
use vtracer::simplify::{CurvePass, SimplifyCurves};

pub struct VecOpts {
    /// 小于此面积(像素)的碎点不画、小洞补上
    pub min_area: usize,
    /// 拐角判定角度(度),越小越容易保留尖角
    pub corner_deg: f64,
    /// 曲线分段长度(像素),越大越平滑、节点越少
    pub segment: f64,
    /// 曲线合并容差(像素),0 = 不合并;越大节点越少
    pub simplify: f64,
    /// 描边前的边缘平滑半径(像素),0 = 不平滑
    pub smooth: usize,
}

pub struct VecPlate<'a> {
    pub name: String,
    pub color: [u8; 3],
    pub plane: &'a [u8],
}

/// 边缘平滑:二值版做 (2r+1)² 方框平均后取半。窗口像素数为奇数,所以互补的两版平滑后仍互补(不会凭空出缝)。
fn smooth_mask(plane: &[u8], w: usize, h: usize, r: usize) -> Vec<bool> {
    if r == 0 {
        return plane.iter().map(|&v| v >= 128).collect();
    }
    let mut sat = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0u32;
        for x in 0..w {
            row += (plane[y * w + x] >= 128) as u32;
            sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + row;
        }
    }
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(w), (y + r + 1).min(h));
            let s = sat[y1 * (w + 1) + x1] + sat[y0 * (w + 1) + x0] - sat[y0 * (w + 1) + x1] - sat[y1 * (w + 1) + x0];
            2 * s > ((x1 - x0) * (y1 - y0)) as u32
        })
        .collect()
}

/// 把取值为 `value`、面积小于 min_area 的 4-连通块翻转(value=true 去碎点,false 补小洞)
fn remove_small(mask: &mut [bool], w: usize, h: usize, min_area: usize, value: bool) {
    if min_area <= 1 {
        return;
    }
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    for start in 0..w * h {
        if seen[start] || mask[start] != value {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        comp.clear();
        while let Some(i) = stack.pop() {
            comp.push(i);
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if !seen[j] && mask[j] == value {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 { visit(i - 1); }
            if x + 1 < w { visit(i + 1); }
            if y > 0 { visit(i - w); }
            if y + 1 < h { visit(i + w); }
        }
        if comp.len() < min_area {
            for &i in &comp {
                mask[i] = !value;
            }
        }
    }
}

/// 组合层面去碎:面积小于 min_area 的同组合 4-连通块,并入与它接壤最多的组合
/// (含空白——两版之间的针孔白点会被填上)。
fn absorb_small(mut keys: Vec<u64>, w: usize, h: usize, min_area: usize) -> Vec<u64> {
    if min_area <= 1 {
        return keys;
    }
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    let mut border: HashMap<u64, usize> = HashMap::new();
    for start in 0..w * h {
        if seen[start] {
            continue;
        }
        let k = keys[start];
        seen[start] = true;
        stack.push(start);
        comp.clear();
        border.clear();
        let mut big = false;
        while let Some(i) = stack.pop() {
            comp.push(i);
            if comp.len() >= min_area {
                big = true;
            }
            let (x, y) = (i % w, i / w);
            let nb = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for j in nb.into_iter().flatten() {
                if keys[j] == k {
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                } else if !big {
                    *border.entry(keys[j]).or_default() += 1;
                }
            }
        }
        if !big {
            if let Some((&to, _)) = border.iter().max_by_key(|&(k2, c)| (*c, *k2)) {
                for &i in &comp {
                    keys[i] = to;
                }
            }
        }
    }
    keys
}

fn num(v: f64) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

/// 追加一段已拟合的边界(可反向)。`first` 时以 M 开头,否则跳过首点(与上一段末点相同)。
/// 同一段在相邻两版中坐标逐字节相同,保证两版边界严丝合缝。
fn emit(g: &FittedGeom, forward: bool, first: bool, s: &mut String, n: &mut usize) {
    match g {
        FittedGeom::Polyline(pts) => {
            if pts.len() < 2 {
                return;
            }
            let pts: Vec<PointF64> = if forward { pts.clone() } else { pts.iter().rev().copied().collect() };
            if first {
                let _ = write!(s, "M{} {}", num(pts[0].x), num(pts[0].y));
                *n += 1;
            }
            for p in &pts[1..] {
                let _ = write!(s, "L{} {}", num(p.x), num(p.y));
                *n += 1;
            }
        }
        FittedGeom::Beziers(cs) => {
            if cs.is_empty() {
                return;
            }
            let cs: Vec<[PointF64; 4]> = if forward { cs.clone() } else { cs.iter().rev().map(|c| [c[3], c[2], c[1], c[0]]).collect() };
            if first {
                let _ = write!(s, "M{} {}", num(cs[0][0].x), num(cs[0][0].y));
                *n += 1;
            }
            for c in &cs {
                let _ = write!(s, "C{} {} {} {} {} {}", num(c[1].x), num(c[1].y), num(c[2].x), num(c[2].y), num(c[3].x), num(c[3].y));
                *n += 1;
            }
        }
    }
}

pub fn write_svg(path: &Path, w: usize, h: usize, dpi: u32, garment: [u8; 3], plates: &[VecPlate], opts: &VecOpts) -> Result<usize> {
    if plates.len() > 64 {
        bail!("矢量化最多支持 64 个色版");
    }

    // 1. 每版二值掩膜
    let masks: Vec<Vec<bool>> = plates
        .par_iter()
        .map(|p| {
            let mut m = smooth_mask(p.plane, w, h, opts.smooth);
            remove_small(&mut m, w, h, opts.min_area, true);
            remove_small(&mut m, w, h, opts.min_area, false);
            m
        })
        .collect();

    // 2. 每像素的版组合(位掩码)→ 稠密编号;空白(只有底色)不建区域
    let keys: Vec<u64> = (0..w * h)
        .into_par_iter()
        .map(|i| masks.iter().enumerate().fold(0u64, |k, (b, m)| if m[i] { k | 1 << b } else { k }))
        .collect();
    drop(masks);
    let keys = absorb_small(keys, w, h, opts.min_area);
    let mut ids: HashMap<u64, usize> = HashMap::new();
    let mut combos: Vec<u64> = Vec::new();
    for &k in &keys {
        if k != 0 && !ids.contains_key(&k) {
            ids.insert(k, combos.len());
            combos.push(k);
        }
    }

    // 3. 组合编号图 → 边界图;每条边界段只拟合一次
    let map = LabelMap {
        width: w as u32,
        height: h as u32,
        labels: keys.par_iter().map(|&k| if k == 0 { OUTSIDE } else { ids[&k] as u32 }).collect(),
        paints: vec![Paint::Solid(Color::new_rgba(0, 0, 0, 255)); combos.len()],
    };
    drop(keys);
    let graph = BoundaryGraph::extract(&map);
    drop(map);

    let corner = opts.corner_deg.to_radians();
    let fitter = SplineSegmentFitter { corner_threshold: corner, length_threshold: opts.segment, ..Default::default() };
    let simplify = SimplifyCurves { tolerance: opts.simplify, corner_threshold: corner };
    let fitted: Vec<FittedGeom> = graph
        .segments
        .par_iter()
        .map(|s| {
            let ring = s.is_ring();
            let g = if ring { fitter.fit_ring(s).geom } else { fitter.fit_open(s).geom };
            match (opts.simplify > 0.0, ring) {
                (false, _) => g,
                (true, true) => simplify.ring(g),
                (true, false) => simplify.open(g),
            }
        })
        .collect();

    // 4. 每版只取"一侧有本版、另一侧没有"的边界段,统一定向成本版在左侧,首尾相接成闭合轮廓。
    //    内部始终在左侧 → 外轮廓与洞自动反向,一条 nonzero 复合路径即可正确填充。
    let has = |region: u32, b: usize| region != OUTSIDE && combos[region as usize] >> b & 1 == 1;
    let results: Vec<(String, usize)> = (0..plates.len())
        .into_par_iter()
        .map(|b| {
            let mut s = String::new();
            let mut n = 0usize;
            // (段号, 正向?);开放段按起点节点索引
            let mut open: HashMap<u32, Vec<(usize, bool)>> = HashMap::new();
            let mut count = 0usize;
            for (i, seg) in graph.segments.iter().enumerate() {
                let (l, r) = (has(seg.left, b), has(seg.right, b));
                if l == r {
                    continue;
                }
                if seg.is_ring() {
                    emit(&fitted[i], l, true, &mut s, &mut n);
                    s.push('Z');
                } else {
                    let start = if l { seg.start } else { seg.end }.unwrap();
                    open.entry(start).or_default().push((i, l));
                    count += 1;
                }
            }
            let end_of = |&(i, fwd): &(usize, bool)| if fwd { graph.segments[i].end } else { graph.segments[i].start }.unwrap();
            let starts: Vec<u32> = open.keys().copied().collect();
            for st in starts {
                while let Some(first) = open.get_mut(&st).and_then(|v| v.pop()) {
                    emit(&fitted[first.0], first.1, true, &mut s, &mut n);
                    count -= 1;
                    let mut node = end_of(&first);
                    while node != st {
                        let Some(next) = open.get_mut(&node).and_then(|v| v.pop()) else { break };
                        emit(&fitted[next.0], next.1, false, &mut s, &mut n);
                        count -= 1;
                        node = end_of(&next);
                    }
                    s.push('Z');
                }
            }
            debug_assert_eq!(count, 0);
            (s, n)
        })
        .collect();
    let (d, nodes): (Vec<String>, Vec<usize>) = results.into_iter().unzip();

    let mm = |px: usize| px as f64 / dpi as f64 * 25.4;
    let hex = |c: [u8; 3]| format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2]);
    let mut out = String::new();
    writeln!(
        out,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{:.2}mm\" height=\"{:.2}mm\" viewBox=\"0 0 {w} {h}\">",
        mm(w),
        mm(h)
    )?;
    writeln!(out, "<rect id=\"底色\" width=\"{w}\" height=\"{h}\" fill=\"{}\"/>", hex(garment))?;
    for (p, body) in plates.iter().zip(&d) {
        writeln!(out, "<g id=\"{}\" fill=\"{}\">\n<path d=\"{body}\"/>\n</g>", p.name, hex(p.color))?;
    }
    out += "</svg>\n";
    std::fs::write(path, out)?;
    Ok(nodes.iter().sum())
}
