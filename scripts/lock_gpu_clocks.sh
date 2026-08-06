# Obtain max GPU clock and memory clock speeds in the format "14001 MHz, 3090 MHz"
LINE=$(nvidia-smi --query-supported-clocks=mem,gr --format=csv | head -n 2 | tail -n 1)
MEM_CLOCK=$(echo $LINE | cut -d',' -f1 | tr -d ' MHz')
GPU_CLOCK=$(echo $LINE | cut -d',' -f2 | tr -d ' MHz')
echo "Locking GPU clock to ${GPU_CLOCK} MHz and memory clock to ${MEM_CLOCK} MHz"
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc $GPU_CLOCK,$GPU_CLOCK
sudo nvidia-smi -lmc $MEM_CLOCK,$MEM_CLOCK
