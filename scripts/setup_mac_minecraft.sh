#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Verificando Java 21 (necesario para compilar el Fabric Mod) ==="
if ! /usr/libexec/java_home -v 21 >/dev/null 2>&1; then
  echo "[!] No se detectó JDK 21. Puedes instalarlo con Homebrew:"
  echo "    brew install --cask temurin@21"
else
  export JAVA_HOME=$(/usr/libexec/java_home -v 21)
  echo "[OK] JAVA_HOME=$JAVA_HOME"
fi

echo "=== 2. Verificando entorno Python (uv) ==="
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.12 || true
  uv pip install --python .venv/bin/python -e ".[ml,dev]"
  echo "[OK] Entorno Python listo en $ROOT_DIR/.venv"
else
  echo "[!] Instala uv (brew install uv) o usa pip install -e '.[ml,dev]'"
fi

echo "=== 3. Instrucciones rápidas para compilar e instalar el Fabric Mod ==="
cat << 'EOF'
1) Instala Minecraft Java Edition (Launcher oficial o Prism Launcher) con perfil Fabric 1.21.1 + Fabric API 0.105.0+1.21.1.
2) Instala JDK 21 (`brew install --cask temurin@21`).
3) Compila el mod usando el Gradle wrapper incluido:
     cd fabric-mod && ./gradlew build
   El .jar autocontenido quedará en: fabric-mod/build/libs/mc-jepa-bridge-1.0.0.jar
4) Copia ese .jar a tu carpeta `mods/` de Minecraft Fabric 1.21.1 y abre tu mundo Arena 3D.
EOF
