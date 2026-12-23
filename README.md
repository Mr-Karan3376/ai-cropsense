# AI CropSense — Satellite-Based AI-Driven Smart Agriculture System

A full-stack **Flask + Scikit-learn + Multi-Layer Satellite GIS + Hybrid Gemini AI** precision agriculture platform that enables farmers to inspect Sentinel-2 vegetation/moisture indices (**NDVI, NDWI, EVI**), diagnose crop stress, compute exact **Smart Irrigation volumes (Liters/Acre)**, and ask questions in **English, తెలుగు, or हिन्दी** with voice playback.

## Map Reliability & Multi-Layer GIS Architecture
- **Tile-Safe Headers:** Uses `Referrer-Policy: strict-origin-when-cross-origin` so Esri World Imagery (Satellite) and OpenStreetMap Street tile servers never return `403`.
- **Dual-CDN Leaflet + Built-In Offline Farm Geo-Canvas:** Loads Leaflet via Cloudflare CDN with jsDelivr fallback, supports live switching between **Esri Satellite**, **OSM Street**, and a built-in **Offline Telangana/AP Farm Geo-Canvas** (with automatic failover if campus Wi-Fi blocks tiles).

## Data, Satellite & AI Transparency (Viva Defense Guide)
- **Swappable Spectral ML Dataset (`data/crop_satellite_training.csv`):** 1,600 labeled Sentinel-2 spectral + agro-weather records (`ndvi, ndwi, evi, soil_moisture_pct, temp_c, rainfall_mm, health_class`). Startup computes and displays live **80/20 Hold-Out Accuracy & Macro-F1**, and users can upload any Sentinel-2/GEE CSV via **Live Retrain** without changing code.
- **Swappable Farm Parcels (`data/telangana_farms.csv`):** 10 representative Telangana & Andhra Pradesh farm plots (Paddy, Cotton, Red Chilli, Turmeric, Maize, Groundnut, Tomato, Soybean). Clicking anywhere else on the map deterministically samples realistic spectral values so live demos work 100% offline without Google Earth Engine authentication failures.
- **Hybrid Multilingual AI Advisor:** Copy `.env.example` to `.env` and add a free [Google AI Studio](https://aistudio.google.com/apikey) key—or paste it in the navbar **⚙️ AI Mode** modal—for live **Gemini 2.5 Flash** advice in English, Telugu, or Hindi. Without a key, the built-in Offline Precision Agriculture Advisor answers NDVI/NDWI, irrigation, and stress-recovery queries cleanly.

## Quick Start (Windows 11)
1. Extract the ZIP (or clone the repo) and double-click **`run_windows.bat`**.
2. Open **`http://127.0.0.1:5000`** in Chrome or Edge.

## Running Automated Red-Hat Edge-Case Tests
```powershell
python test_cropsense_edge_cases.py
```
