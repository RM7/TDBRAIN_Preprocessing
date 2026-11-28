{
  description = "TDBRAIN Preprocessing isolated dev environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        python = pkgs.python311;
      in {
        devShells.default = pkgs.mkShell {
          packages = [ python pkgs.uv ];
          shellHook = ''
            set -eu
            export UV_PYTHON="${python}/bin/python"
            uv sync --frozen
            source "$PWD/.venv/bin/activate"
            export PYTHONPATH="$PWD/TD_BRAIN_code${PYTHONPATH:+:$PYTHONPATH}"
            echo "TDBRAIN Python environment ready."
          '';
        };
      });
}
