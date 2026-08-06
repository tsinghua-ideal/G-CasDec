SCRIPT_DIR=$(dirname "$0")
BIT_WIDTH=$(cat "$SCRIPT_DIR/bitpack.txt")
./build/tool/decompress -i ./data/test/bitpack-$BIT_WIDTH.dat --checksum $@
