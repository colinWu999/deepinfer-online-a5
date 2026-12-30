#!/usr/bin/env bash
# Transfer one tagged runtime image in a fresh directory. Load trusted bundles only.
set -euo pipefail
umask 077
usage() {
    echo "Usage: bash deploy/online/archive.sh save IMAGE:TAG NEW_DIR | load DIR" >&2
    exit 2
}
case "${1:-}" in
    save)
        [[ $# == 3 ]] || usage
        image=$2
        [[ "$image" != -* && "${image##*/}" == *:?* && "$image" != *@* ]] || usage
        id=$(docker image inspect --format '{{.Id}}' "$image")
        mkdir -- "$3"
        cd -- "$3"
        printf '%s\n%s\n' "$image" "$id" >image.txt
        docker image save -o image.tar "$image"
        sha256sum image.tar image.txt >SHA256SUMS
        ;;
    load)
        [[ $# == 2 ]] || usage
        cd -- "$2"
        sha256sum image.tar image.txt | cmp - SHA256SUMS
        mapfile -t meta <image.txt
        [[ ${#meta[@]} == 2 && "${meta[0]}" != -* && "${meta[1]}" =~ ^sha256:[a-f0-9]{64}$ ]] || usage
        image=${meta[0]}
        id=${meta[1]}
        if existing=$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null); then
            if [[ "$existing" != "$id" ]]; then
                echo "Refusing to replace a different local image tagged $image" >&2
                exit 1
            fi
        else
            docker image load -i image.tar
            [[ "$(docker image inspect --format '{{.Id}}' "$image")" == "$id" ]] || {
                echo "Unexpected image ID" >&2; exit 1;
            }
        fi
        ;;
    *) usage ;;
esac
printf '%s %s\n' "$image" "$id"
