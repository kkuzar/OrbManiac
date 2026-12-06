fn main() {
    println!("cargo:rerun-if-changed=../core");
    cc::Build::new().cpp(true).std("c++17").opt_level(3)
        .file("../core/cpu.cpp").compile("sgp4vis");
}
