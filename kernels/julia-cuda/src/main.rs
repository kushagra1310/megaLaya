// The `julia-cuda` binary: Julia-1's CLI (`julia_cli.rs`), or GLiDE-0.4B's (`glide_cli.rs`) with
// the `glide` feature. Included, not modules, so each stays an ordinary binary crate root.
#[cfg(not(feature = "glide"))]
include!("julia_cli.rs");
#[cfg(feature = "glide")]
include!("glide_cli.rs");
