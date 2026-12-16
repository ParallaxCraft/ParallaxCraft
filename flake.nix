{
  description = "ParallaxCraft: photogrammetry in Rust (work in progress)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" "x86_64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f (import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
      }));
    in
    {
      packages = forAll (pkgs:
        let
          lib = pkgs.lib;
          # The toolchain the project is developed and checked with: rust-toolchain.toml only.
          toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          rustPlatform = pkgs.makeRustPlatform { cargo = toolchain; rustc = toolchain; };
          cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
          # Runtime libraries the GPU and window code open at run time on Linux.
          runtimeLibs = lib.optionals pkgs.stdenv.isLinux (with pkgs; [
            vulkan-loader
            wayland
            libxkbcommon
            libGL
            xorg.libX11
            xorg.libXcursor
            xorg.libXi
            xorg.libXrandr
          ]);
          parallaxcraft = rustPlatform.buildRustPackage {
            pname = "parallaxcraft";
            version = cargoToml.workspace.package.version;
            # Only what the build reads: not the photo fixtures.
            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./.cargo
                ./crates
                ./xtask
                ./brand
              ];
            };
            cargoLock = {
              lockFile = ./Cargo.lock;
              allowBuiltinFetchGit = true;
            };
            cargoBuildFlags = [ "-p" "parallaxcraft-cli" "-p" "parallaxcraft" ];
            doCheck = false; # the test suite runs in CI on every snapshot
            nativeBuildInputs = [ pkgs.pkg-config pkgs.makeWrapper ];
            buildInputs = lib.optionals pkgs.stdenv.isLinux (with pkgs; [ libxkbcommon wayland udev ]);
            postInstall = lib.optionalString pkgs.stdenv.isLinux ''
              for b in $out/bin/parallaxcraft $out/bin/parallaxcraft-cli; do
                wrapProgram "$b" --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runtimeLibs}
              done
            '';
            meta = {
              description = "Photogrammetry: photos to cameras, depth maps, dense cloud, mesh and orthomosaic";
              homepage = "https://github.com/ParallaxCraft/ParallaxCraft";
              license = with lib.licenses; [ mit asl20 ];
              mainProgram = "parallaxcraft";
              platforms = systems;
            };
          };
        in
        {
          inherit parallaxcraft;
          default = parallaxcraft;
        });

      apps = forAll (pkgs: let p = self.packages.${pkgs.system}.parallaxcraft; in {
        default = { type = "app"; program = "${p}/bin/parallaxcraft"; };
        parallaxcraft = { type = "app"; program = "${p}/bin/parallaxcraft"; };
        cli = { type = "app"; program = "${p}/bin/parallaxcraft-cli"; };
      });
    };
}
