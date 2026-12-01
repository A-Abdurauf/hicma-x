# Weak-scaling sweep in the form of Fig. 9 of the paper: 3D squared exponential (the paper's matrix), tile 2048, PR head + PaRSEC patch, low tier MXFP8.
W=$HOME/mx-runs/ws; B=$HOME/hicma-x-np/build-gsl; export CHECK=0 LOGDIR=$W/logs
S1="32768 49152 65536 81920 98304 114688 131072 147456"
S4="32768 65536 98304 131072 163840 196608 229376 262144"
S8="45056 90112 135168 180224 225280 270336 315392 360448 405504"
CFG="1.0e-4:online 1.0e-4:offline 1.0e-6:online 1.0e-6:offline 1.0e-8:online 1.0e-8:offline"
fp64acc() { cat $W/fp64acc.txt 2>/dev/null || echo 1.0e-14; }
g4() { # g4 <N> <acc> <mode> <tag> [flags]: one run on the 4 GPUs of this node
  n=$1; a=$2; m=$3; t=$4; shift 4; ( cd $HOME/mx-runs/pr15 && GPUS=4 BUILD=$B ./run15.sh q3_${n}_2048 $a $m $t "$@" ) >> $W/g4_$(hostname -s).txt; }
