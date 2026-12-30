#!/bin/bash
for n in 1 2 4 6; do
  kubectl -n vision scale deployment/detector --replicas=$n
  kubectl -n vision rollout status deployment/detector
  echo "replicas: $n"
  time (seq 300 | xargs -P 16 -I{} curl -s -o /dev/null -F file=@street.jpg http://192.168.64.102:$PORT/detect)
done
