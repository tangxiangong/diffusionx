#[cfg(any(feature = "cuda", feature = "cuda-oxide", feature = "metal"))]
use std::{env, path::PathBuf, process::Command};

#[cfg(any(
    all(feature = "cuda", feature = "cuda-oxide"),
    all(feature = "cuda", feature = "metal"),
    all(feature = "cuda-oxide", feature = "metal")
))]
compile_error!("Select only one GPU backend: cuda, cuda-oxide or metal");

fn main() {
    #[cfg(feature = "metal")]
    build_metal();
    #[cfg(any(feature = "cuda", feature = "cuda-oxide"))]
    build_cuda();
}

#[cfg(any(feature = "cuda", feature = "cuda-oxide"))]
const CUDA_KERNELS: [&str; 4] = ["bm", "random", "levy", "ou"];

#[cfg(feature = "cuda-oxide")]
fn prepare_oxide_build(dir: &std::path::Path) -> std::io::Result<()> {
    use std::fs;

    // Keep the Git-only device dependency and oxide's Cargo targets in OUT_DIR.
    // A nested Cargo.toml in the source tree would exclude the kernels from crates.io.
    let source = "kernels/cuda-kernel-rs";
    println!("cargo:rerun-if-changed={source}");
    fs::create_dir_all(dir)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if entry.path().extension().is_some_and(|ext| ext == "rs") {
            fs::copy(entry.path(), dir.join(entry.file_name()))?;
        }
    }
    let mut manifest = String::from(
        r#"[package]
name = "cuda-kernel-rs"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
cuda-device = { git = "https://github.com/NVIDIA/cuda-rust.git", rev = "42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e" }
"#,
    );
    for kernel in CUDA_KERNELS {
        manifest.push_str(&format!(
            r#"
[[example]]
name = "{kernel}"
path = "{kernel}.rs"
crate-type = ["rlib"]
"#
        ));
    }
    fs::write(dir.join("Cargo.toml"), manifest)
}

#[cfg(feature = "cuda-oxide")]
fn local_cuda_target() -> Option<String> {
    use cudarc::driver::{result, sys};
    use sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
    };

    // Probe the system CUDA driver before cudarc tries to load it on GPU-less builders.
    if !unsafe { sys::is_culib_present() } {
        return None;
    }
    result::init().ok()?;
    let device = result::device::get(0).ok()?;
    // SAFETY: Both attributes are queried on the device returned by cuDeviceGet.
    let attribute = |key| unsafe { result::device::get_attribute(device, key).ok() };
    Some(format!("sm_{}{}", attribute(MAJOR)?, attribute(MINOR)?))
}

#[cfg(any(feature = "cuda", feature = "cuda-oxide"))]
fn build_cuda() {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Missing OUT_DIR"));
    #[cfg(feature = "cuda")]
    {
        println!("cargo:rerun-if-changed=kernels/cuda-kernel/utils.cu");
        println!("cargo:rerun-if-changed=kernels/cuda-kernel/gaussian_moments.cu");
    }
    #[cfg(feature = "cuda-oxide")]
    {
        for key in [
            "CUDA_OXIDE_TARGET",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
        ] {
            println!("cargo:rerun-if-env-changed={key}");
        }
        let dir = out_dir.join("cuda-kernel-rs");
        prepare_oxide_build(&dir).expect("Failed to prepare the cuda-oxide build");
        let mut rustup = Command::new("rustup");
        if env::var_os("CUDA_OXIDE_TARGET").is_none()
            && env::var("HOST") == env::var("TARGET")
            && let Some(target) = local_cuda_target()
        {
            rustup.env("CUDA_OXIDE_TARGET", target);
        }
        let status = rustup
            .args([
                "run",
                "1.99.1",
                "cargo",
                "oxide",
                "build",
                "--",
                "--release",
                "--examples",
            ])
            .current_dir(&dir)
            .env("CARGO_TARGET_DIR", dir.join("target"))
            .env("CUDA_OXIDE_PTX_DIR", &out_dir)
            .env_remove("RUSTC")
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .status()
            .expect("Failed to start cargo oxide build");
        assert!(status.success(), "cargo oxide build failed: {status}");
    }

    for kernel in CUDA_KERNELS {
        let ptx_path = out_dir.join(format!("{kernel}.ptx"));
        #[cfg(feature = "cuda")]
        {
            let kernel_file = format!("kernels/cuda-kernel/{kernel}.cu");
            println!("cargo:rerun-if-changed={kernel_file}");
            let status = Command::new("nvcc")
                .arg("-ptx")
                .arg(&kernel_file)
                .arg("-o")
                .arg(&ptx_path)
                .status()
                .expect("Failed to execute nvcc. Is CUDA installed and nvcc in PATH?");
            assert!(status.success(), "nvcc failed with status: {status}");
        }
        assert!(ptx_path.is_file(), "Missing {}", ptx_path.display());
        println!(
            "cargo:rustc-env={}_KERNEL_PTX={}",
            kernel.to_uppercase(),
            ptx_path.display()
        );
    }
}

#[cfg(feature = "metal")]
fn build_metal() {
    println!("cargo:rerun-if-changed=build.rs");

    let kernels = ["bm", "levy", "ou", "random"];
    let kernel_dir = "kernels/metal-kernel";

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));

    // Read utils.metal content for inclusion
    let utils_path = format!("{kernel_dir}/utils.metal");
    println!("cargo:rerun-if-changed={utils_path}");

    for kernel in kernels {
        let kernel_file = format!("{kernel_dir}/{kernel}.metal");
        println!("cargo:rerun-if-changed={kernel_file}");

        let metallib_path = out_dir.join(format!("{kernel}.metallib"));
        let air_path = out_dir.join(format!("{kernel}.air"));

        // Compile .metal to .air (Apple Intermediate Representation)
        let status = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-c",
                &kernel_file,
                "-I",
                kernel_dir, // Include directory for utils.metal
                "-o",
                air_path.to_str().expect("Invalid AIR path"),
            ])
            .status()
            .expect("Failed to execute xcrun metal. Is Xcode installed?");

        if !status.success() {
            panic!("Metal compiler failed with status: {status}");
        }

        // Link .air to .metallib
        let status = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metallib",
                air_path.to_str().expect("Invalid AIR path"),
                "-o",
                metallib_path.to_str().expect("Invalid metallib path"),
            ])
            .status()
            .expect("Failed to execute xcrun metallib");

        if !status.success() {
            panic!("Metal linker failed with status: {status}");
        }

        let upper_kernel = kernel.to_uppercase();

        println!(
            "cargo:rustc-env={upper_kernel}_KERNEL_METALLIB={}",
            metallib_path.display()
        );
    }
}
