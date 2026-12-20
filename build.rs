fn main() {
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/app/blackwall.ico");
        res.set("ProductName", "Blackwall (Alpha)");
        res.set("FileDescription", "Blackwall (Alpha)");
        if let Err(err) = res.compile() {
            println!("cargo:warning=failed to embed Windows icon: {err}");
        }
        println!("cargo:rerun-if-changed=assets/app/blackwall.ico");
    }
}
