# Model Forge Providers

![Model Forge Providers Banner](../docs/assets/model-forge-providers-banner.png)

**Curated local & LAN model-provider profiles for Hermes — run Hermes chat on local MoE engines (Strata, Project Maya) with keyless `/model` routing, auto-discovered endpoints, and vision/reasoning capabilities.**

## What It Does

`model-forge-providers` is the companion `model-provider` plugin for [Model Forge](../README.md). It registers keyless local and LAN provider profiles so models served by **Strata** and **Project Maya** (and any configured OpenAI-compatible `/v1` endpoint) appear directly in `hermes model` and `/model` with accurate context length and capability metadata.

## Quickstart

1. Install `model-forge-providers` from the Hermes Plugin Marketplace (alongside `model-forge`).
2. Point your engine endpoint via environment variable, Model Forge settings, or `custom_providers` (e.g. `http://192.0.2.10:8080/v1`).
3. Run `hermes model` or `/model` in Hermes chat and pick your served model.

## Disclosure

Sends prompts and `/v1/models` listing requests only to user-configured endpoints. No third-party network calls, no shell commands, no stored credentials, and no telemetry.
