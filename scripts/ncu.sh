profile_name="$1"
shift
if [ -z "$profile_name" ] || [ -z "$1" ]; then
    echo "Usage: ncu.sh <profile_name> <command>"
    exit 1
fi
ncu_dir="./nsight-compute"
mkdir -p "$ncu_dir"
profile_dir="$ncu_dir/$profile_name"
echo "Profiling results will be saved to $profile_dir"
ncu --config-file off --export "$profile_dir" --force-overwrite --set full "$@"
