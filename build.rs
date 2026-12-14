use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const PROBED_NVCC_PATHS: &[&str] = &[
    "/usr/local/cuda/bin/nvcc",
    "/usr/local/cuda-12/bin/nvcc",
    "/usr/local/cuda-13/bin/nvcc",
];

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("NVCC") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if Command::new("nvcc").arg("--version").output().is_ok() {
        return Some(PathBuf::from("nvcc"));
    }
    for candidate in PROBED_NVCC_PATHS {
        let p = Path::new(candidate);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn compile_fatbin(nvcc: &Path, src: &Path, out: &Path, define: Option<&str>) {
    let mut cmd = Command::new(nvcc);
    cmd.arg("--fatbin")
        .arg("-O3")
        .arg("--use_fast_math")
        .arg("--extra-device-vectorization")
        .arg("-std=c++17")
        .arg("-I")
        .arg("src");

    if let Some(def) = define {
        cmd.arg(def);
    }

    // Default multi-arch fatbin covers all AWS EC2 / LMI G-series spot GPUs:
    //   sm_75 = g4dn (T4, 16 GB)
    //   sm_86 = g5   (A10G, 24 GB)
    //   sm_89 = g6   (L4, 24 GB) & g6e (L40S, 48 GB)
    //   compute_89 PTX = forward-compatible JIT for Hopper/Blackwell+
    // Override with INKY_CUDA_ARCH=sm_89 for faster single-arch dev builds.
    if let Ok(arch) = env::var("INKY_CUDA_ARCH") {
        let arch = arch.trim();
        if let Some(rest) = arch.strip_prefix("sm_") {
            let compute = format!("compute_{rest}");
            cmd.arg("-gencode")
                .arg(format!("arch={compute},code=[{arch},{compute}]"));
        } else {
            cmd.arg("-gencode")
                .arg(format!("arch={arch},code={arch}"));
        }
    } else {
        cmd.arg("-gencode").arg("arch=compute_75,code=sm_75");
        cmd.arg("-gencode").arg("arch=compute_86,code=sm_86");
        cmd.arg("-gencode")
            .arg("arch=compute_89,code=[sm_89,compute_89]");
    }

    cmd.arg(src).arg("-o").arg(out);

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));
    assert!(
        status.success(),
        "nvcc failed compiling {} (define={define:?})",
        src.display()
    );
}

fn env_truthy(name: &str) -> bool {
    matches!(
        env::var(name).ok().as_deref().map(str::trim),
        Some(v) if !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false")
    )
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(cuda_enabled)");
    println!("cargo:rerun-if-changed=src/kernels.cu");
    println!("cargo:rerun-if-changed=src/prefill.cu");
    println!("cargo:rerun-if-changed=src/batch.cu");
    println!("cargo:rerun-if-changed=src/sparse.cu");
    println!("cargo:rerun-if-changed=src/emeans.cu");
    println!("cargo:rerun-if-changed=src/trellis.cu");
    println!("cargo:rerun-if-changed=src/all_kernels.cu");
    println!("cargo:rerun-if-env-changed=INKY_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=INKY_FORCE_CUDA");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=PATH");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let force_cuda = env_truthy("INKY_FORCE_CUDA");
    let nvcc = if target_os == "linux" || force_cuda {
        find_nvcc()
    } else {
        None
    };

    if force_cuda && nvcc.is_none() {
        panic!("INKY_FORCE_CUDA is enabled but nvcc was not found in NVCC, PATH, or /usr/local/cuda*/bin/nvcc");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let fp16_out = out_dir.join("kernels_fp16.fatbin");
    let kv8_out = out_dir.join("kernels_kv8.fatbin");
    let kv4_out = out_dir.join("kernels_kv4.fatbin");

    if let Some(nvcc) = nvcc {
        let entry = Path::new("src/all_kernels.cu");
        compile_fatbin(&nvcc, entry, &fp16_out, None);
        compile_fatbin(&nvcc, entry, &kv8_out, Some("-DKV8=1"));
        compile_fatbin(&nvcc, entry, &kv4_out, Some("-DKV4=1"));
        println!("cargo:rustc-cfg=cuda_enabled");
        println!("cargo:rustc-link-lib=dylib=cuda");
        // Standard CUDA driver stub search paths for container/EC2 builds
        for libdir in [
            "/usr/local/cuda/lib64/stubs",
            "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
        ] {
            if Path::new(libdir).exists() {
                println!("cargo:rustc-link-search=native={libdir}");
            }
        }
    } else {
        if target_os == "linux" {
            for candidate in PROBED_NVCC_PATHS {
                println!("cargo:rerun-if-changed={candidate}");
            }
        }
        println!(
            "cargo:warning=nvcc not detected (target_os={target_os}); compiling with CUDA stub backend. Build on a Linux+CUDA EC2 GPU instance to enable GPU execution."
        );
        std::fs::write(&fp16_out, b"").unwrap();
        std::fs::write(&kv8_out, b"").unwrap();
        std::fs::write(&kv4_out, b"").unwrap();
    }
}
