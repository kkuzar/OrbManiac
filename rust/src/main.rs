//! svcpu IN_DIR OUT_FILE [LAUNCH_STEPS] : runs the input contract on all CPU cores and writes pass.bin.
use rayon::prelude::*;
use std::io::Write;

#[repr(C)]
struct Job { n_sat: u32, n_grp: u32, n_step: u32, tail: u32, dt_min: f32, n_band: u32, gmst0: u64, dgmst: u64 }
extern "C" {
    fn sv_cpu(jb: *const Job, sat: *const u64, grp: *const u64, tab: *const u64, s: u32, g: u32, k0: u32, k1: u32,
              out: *mut u64, cap: usize) -> usize;
}

fn read_u64(path: String) -> Vec<u64> { // u64 storage keeps the C++ structs 8-byte aligned
    let b = std::fs::read(&path).expect(&path);
    b.chunks(8).map(|c| { let mut a = [0u8; 8]; a[..c.len()].copy_from_slice(c); u64::from_le_bytes(a) }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: svcpu IN_DIR OUT_FILE [LAUNCH_STEPS]");
    let launch: u32 = a.get(3).map_or(86_400, |x| x.parse().unwrap()); // steps per launch block
    assert!((1..=131_072).contains(&launch), "LAUNCH_STEPS must be 1..131072 (the AOS offset has 17 bits)");
    let rd = |n: &str| read_u64(format!("{}/{}", a[1], n));
    let (jb, sat, grp, tab) = (rd("job.bin"), rd("sat.bin"), rd("grp.bin"), rd("tab.bin"));
    assert!(jb.len() == 5, "job.bin must be 40 B");
    let job = unsafe { &*(jb.as_ptr() as *const Job) };
    let (ns, ng, nb) = (job.n_sat as usize, job.n_grp as usize, job.n_band as usize);
    assert!(sat.len() == 21 * ns && grp.len() == 23_936 * ng && tab.len() == 64_800 * nb * ng, "file sizes do not agree with job.bin");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).expect(&a[2]));
    for g in 0..job.n_grp {
        for k0 in (0..job.n_step).step_by(launch as usize) {
            let k1 = (k0 + launch).min(job.n_step);
            let recs: Vec<u64> = (0..job.n_sat).into_par_iter().flat_map_iter(|s| {
                let mut v = vec![0u64; 4096];
                loop {
                    let n = unsafe { sv_cpu(job, sat.as_ptr(), grp.as_ptr(), tab.as_ptr(), s, g, k0, k1, v.as_mut_ptr(), v.len()) };
                    if n <= v.len() { v.truncate(n); return v; }
                    v.resize(n, 0);
                }
            }).collect();
            for x in [k0 as u64, recs.len() as u64].iter().chain(&recs) { f.write_all(&x.to_le_bytes()).unwrap(); }
        }
    }
}
