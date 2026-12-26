# Skill Lab Docker check

This source bundle contains a synthetic demo, its migrations and the container smoke check. Run it in a Docker-capable environment with Bash, Python 3 and curl. It needs access to the public dependency and image registries. No Git credentials or model key is needed.

```sh
bash scripts/ci_smoke.sh
```

The script builds the image locally and starts a disposable PostgreSQL container. It publishes the temporary web service on loopback port 18080, checks both fixtures, and removes its containers and network on exit. The local app image remains cached. The script does not push or deploy the image. This bundle excludes the Git history, local reports, private profiles and pilot labels. Container verification is pending.
