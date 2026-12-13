#!/bin/bash
# Parallel per-image fetch of COCO val2014 images used by the annotations.
list=$1; outdir=$2; jobs=${3:-16}
mkdir -p "$outdir"
fetch() {
  name=$1
  [ -s "$outdir/$name" ] && return 0
  for try in 1 2 3 4 5; do
    curl -sL --max-time 120 -o "$outdir/$name.part" "http://images.cocodataset.org/val2014/$name" && mv "$outdir/$name.part" "$outdir/$name" && return 0
    sleep 3
  done
  echo "FAILED $name" >> "$outdir/_failed.txt"
}
export -f fetch; export outdir
cat "$list" | xargs -P "$jobs" -I{} bash -c 'fetch "$@"' _ {}
