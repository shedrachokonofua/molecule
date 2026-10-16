fn main() {
    let version = git2::Version::get();
    let (major, minor, rev) = version.libgit2_version();
    println!("libgit2 {major}.{minor}.{rev}");
}
