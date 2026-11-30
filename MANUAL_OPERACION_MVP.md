# Manual de Operación del Sistema (Runbook Operativo — Requisito 9 MVP v1.0)

**Sistema:** FreshGuard Vision AI — Prototipo Definitivo Operativo (`MVP v1.0`)  
**Componente:** Nodo Cloud-Edge (`FastAPI` + `YOLOv11n v1.0` + `YuNet ONNX` + `SQLite/PostgreSQL`)

---

## 1. Verificación Diaria de Salud del Servicio (`Healthcheck`)

Para comprobar que el servicio, el modelo `best.pt` y el pipeline MLOps están activos:
```bash
curl -s http://localhost:8000/api/v1/health
```
**Respuesta esperada (`HTTP 200 OK`):**
```json
{
  "status": "ok",
  "version": "v1.0",
  "model": "v1.0-mvp-prod (YOLOv11n Fine-Tuned)"
}
```

---

## 2. Procedimiento Operativo si el Servicio Cae (Recuperación ante Fallos)

Si el endpoint `/api/v1/health` no responde o devuelve `HTTP 5xx`:

1. **Si corre mediante Docker Compose (Entorno de Staging/Producción):**
   ```bash
   # 1. Revisar bitácora de errores del contenedor
   docker compose logs --tail=50 freshguard-edge-api

   # 2. Reiniciar el servicio automáticamente (política restart: unless-stopped)
   docker compose restart freshguard-edge-api
   ```
2. **Si corre directamente en nodo Edge Linux/Windows:**
   ```bash
   # Reiniciar el proceso uvicorn con la clave de API configurada en variable de entorno
   export FRESHGUARD_API_KEY="fg-token-demo-v1"
   .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. **Si la base de datos local presenta bloqueo o requiere reinicio limpio:**
   Enviar petición autenticada al endpoint de limpieza:
   ```bash
   curl -X POST http://localhost:8000/api/v1/reset -H "X-API-Key: fg-token-demo-v1"
   ```

---

## 3. Procedimiento Operativo si el Modelo se Degrada (Deriva / Model Drift)

El módulo `app/mlops.py` monitorea continuamente la confianza promedio de las detecciones en producción (`/api/v1/mlops/status`). Si la confianza media cae por debajo del umbral del **65.0%** (`drift_detected = true`):

1. **Paso 1 — Generar nuevas escenas mixtas con las capturas recientes del anaquel:**
   ```bash
   .venv/bin/python scripts/generar_dataset_mixto_anaquel.py
   ```
2. **Paso 2 — Ejecutar el Ajuste Fino (Fine-Tuning reproducible de 15 épocas con `close_mosaic=0`):**
   ```bash
   .venv/bin/python scripts/entrenar_modelo.py
   ```
3. **Paso 3 — Validar en la Compuerta de Aceptación MLOps ($P \ge 90\%$ y $\text{mAP}@50 \ge 92\%$):**
   ```bash
   .venv/bin/python scripts/mlops_pipeline.py
   ```
   - Si `gate_passed = true`, el nuevo `best.pt` se promueve a producción.
   - Si `gate_passed = false`, la compuerta **bloquea el despliegue** y mantiene activo el último checkpoint validado (`v1.0-mvp-prod`).
4. **Paso 4 — Ejecutar la suite de pruebas automatizadas antes de abrir tráfico:**
   ```bash
   .venv/bin/pytest tests/ -v
   ```
