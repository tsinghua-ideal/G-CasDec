SCRIPT_DIR=$(dirname "$0")
BIT_WIDTH=$(cat "$SCRIPT_DIR/bitpack.txt")
./build/tool/compress -g --rows 268435456 --bitpack $BIT_WIDTH -o ./data/test/bitpack-$BIT_WIDTH.dat --checksum $@
