# Kubernetes + LibreYOLO lab

1. Replace `ghcr.io/YOU` in `k8s/30-model-job.yaml` and `k8s/40-detector.yaml`.
2. Set the NFS server IP in `k8s/20-storage.yaml`.
3. Create the `pg-auth` Secret before applying `10-postgres.yaml`.
4. Apply files 00 to 50 in number order (milestones 3 to 5). Files 60 and up are for later milestones and say what they need.
5. `overlays/dev` and `overlays/prod` are Kustomize settings for milestone 7.

Validated against the Kubernetes 1.37 schemas (except custom resources: files 60, 73, 74, 75 and 80).
The app was run against PostgreSQL 16 with untrained weights exported to ONNX.
The images have not been built, and nothing has been run on a kubeadm/UTM cluster or with the published LibreYOLO9t weights.
