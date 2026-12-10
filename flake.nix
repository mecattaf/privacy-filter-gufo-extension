{
  description = "OpenAI Privacy Filter (openai/privacy-filter) for Gufo";
  inputs.gufo.url = "github:gufo-org/gufo/06aea4c2a05a199eb053e10a14ec6ee4b858673f";
  inputs.nixpkgs.follows = "gufo/nixpkgs";
  outputs = { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      engine = gufo.packages.${system}.release;
      cargoDeps = pkgs.rustPlatform.importCargoLock {
        lockFile = ./src/privacy_filter/tokenizer-rs/Cargo.lock;
      };
      modules = pkgs.runCommand "gufo-privacy-filter-modules-0.1.0" {
        CARGO_BUILD_JOBS = "4";
      } ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        mkdir -p "$CARGO_HOME"
        cat > "$CARGO_HOME/config.toml" <<CARGO_CONFIG
        [source.crates-io]
        replace-with = "vendored-sources"
        [source.vendored-sources]
        directory = "${cargoDeps}"
        [net]
        offline = true
        CARGO_CONFIG
        export GUFO_SDK_DIR=${engine.sdk}/lib/gufo/sdk
        export GUFO_EXTENSIONS_DIR=$out
        ${engine}/bin/gufo extension install ${self} --yes
        rm -f "$out/.lock"
        ${engine}/bin/gufo diagnose --section extensions
      '';
      package = pkgs.runCommand "gufo-privacy-filter-0.41.0" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        passthru = { inherit engine modules cargoDeps; };
        meta.mainProgram = "gufo";
      } ''
        mkdir -p "$out/bin"
        makeWrapper ${engine}/bin/gufo "$out/bin/gufo" \
          --set-default GUFO_EXTENSIONS_DIR ${modules}
      '';
    in {
      packages.${system} = {
        default = package;
        inherit modules;
        cargo-deps = cargoDeps;
      };
      devShells.${system}.default = gufo.devShells.${system}.default;
    };
}
