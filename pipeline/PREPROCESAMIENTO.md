# Pipeline de preprocesamiento PET v2 (revisión JMI-260582)

Script: `preprocess_pet.py` (parámetros en el diccionario `PARAMS`). Este pipeline reemplaza al original,
cuyos parámetros no se conservaron; **todos los scans (cohorte original y nuevos) se reprocesan con él**,
de modo que ninguna diferencia de procesamiento queda alineada con el diagnóstico.

## Entradas
| Recurso | Archivo | Origen |
|---|---|---|
| Plantilla | `templates/MNI152_PET_1mm.nii` | La misma del pipeline original. 200×215×180, 1 mm, origen (−91, −127, −73) |
| Máscara de cerebro | `templates/brain_mask_recuperada_de_FDG.nii.gz` | Recuperada del soporte (idéntico en todos los sujetos) de los volúmenes FDG del pipeline original; 1 886 539 vóxeles |
| Referencia FDG | `templates/ref_pons_FDG.nii.gz` | GAAIN Centiloid `voi_Pons_1mm.nii` (Klunk et al., Alzheimer's & Dementia 2015), remuestreada por vecino más cercano a la rejilla de la plantilla |
| Referencia AV45 | `templates/ref_wholecerebellum_AV45.nii.gz` | GAAIN Centiloid `voi_WhlCbl_1mm.nii`, igual que arriba |
| Imágenes | `dicom/<TRACER>/<SUJETO>/<IMAGE_ID>/` | IDA, tipo *Original*, DICOM; seleccionadas en `cohort/scans_master_v2.csv` |

QC de la ubicación de las VOIs sobre la plantilla: `qc/templates_vois.png`
(centro del pons en (−0.6, −28.3, −34.4) mm; del cerebelo en (−0.9, −61.0, −35.5) mm).

## Pasos y parámetros
| # | Paso | Parámetros |
|---|---|---|
| 1 | DICOM → NIfTI | `dcm2niix -z y -b y` (JSON con `FrameDuration`). Si salen varios NIfTI, se usa el de mayor tamaño |
| 2 | Ventana temporal | Se promedian los últimos **30 min** (FDG, 30–60 min p.i.) o **20 min** (AV45, 50–70 min p.i.) de la adquisición, sumando `FrameDuration` desde el último frame. Adquisiciones estáticas (1 frame) se usan tal cual. Las series *Early* (frames de perfusión de AV45) se excluyeron al seleccionar imágenes |
| 3 | Corrección de movimiento | Registro **rígido** (ANTs, métrica Mattes MI) de cada frame a la media de los frames seleccionados; se promedian los frames corregidos. Se registra la traslación máxima (mm) |
| 4 | Normalización espacial | Registro directo PET→plantilla con ANTsPy: inicialización por **centro de masa**, luego **rígido + afín** (Mattes MI; iteraciones 2100/1200/1200/10; factores 6/4/2/1; sigmas 3/2/1/0 vóx) y **SyN** (Mattes MI; iteraciones 40/20/0; grad step 0.2; flow σ 3; total σ 0). Remuestreo lineal a 1 mm. Semilla aleatoria 42, 4 hilos ITK |
| 5 | SUVR | Vóxel / media en la VOI de referencia ∩ máscara de cerebro, en espacio plantilla (pons para FDG; cerebelo completo para AV45) |
| 6 | Máscara y suavizado | **Primero** máscara de cerebro (espacio plantilla), **después** filtro gaussiano 3D isotrópico de **6 mm FWHM** (σ = 2.548 mm). Mismo orden para ambos trazadores |
| 7 | QC | **Fracción de la señal de la cabeza dentro de la máscara de cerebro** (válida para ambos trazadores); correlación con la plantilla (solo informativa en FDG: la plantilla tiene contraste tipo FDG y en AV45 amiloide-negativo es negativa por diseño); mediana de SUVR; fracción de cerebro fuera del campo de visión; montaje PNG en `qc/preproc/` |

## Validación contra el pipeline original
Mismo scan (FDG, 002_S_0295, I239487) procesado con ambos pipelines:
correlación voxel a voxel **r = 0.981**; patrón de asimetría izquierda–derecha r = 0.986 (orientación correcta);
SUVR medio 1.26 (v2) vs 1.34 (original), diferencia atribuible a la VOI de pons de GAAIN.
Prueba en el clúster: ~2 min y ~2 GB de RAM por scan (4 CPUs).

## Elección de plantilla para AV45 (v2.2, respuesta a R1-7a)
**Decisión: FDG y AV45 se registran a la misma plantilla PET (`MNI152_PET_1mm`).** Se evaluó como alternativa
una plantilla de florbetapir propia del estudio y se descartó por introducir error dependiente del diagnóstico.

Motivación de la prueba: la plantilla PET tiene contraste tipo FDG; el de florbetapir es casi inverso en
amiloide-negativos y parecido en amiloide-positivos, lo que podría producir errores dependientes del estatus.

Procedimiento:
1. Todos los AV45 registrados a `MNI152_PET_1mm` (versión final, `processed/AV45/`).
2. **Estatus amiloide**: SUVR cortical (VOI cortical GAAIN `voi_ctx`, ref. cerebelo completo) ≥ **1.11** = A+
   (AD 100 A+/15 A−; CN 68 A+/204 A−).
3. **Plantilla AV45 alternativa** (`build_av45_template.py`): promedio de 167 A+ y 167 A− (QC ≥ p5),
   simetrizado → `experimentos/AV45_template_v2.nii.gz`. Todos los AV45 registrados a ella
   (`--av45_template_estudio`) → `experimentos/processed_AV45_plantilla_AV45/`.
4. **Consistencia FDG–AV45** (`paired_consistency.py`, `paired_consistency_summary.py`): en 242 sujetos con
   FDG y AV45 de la misma visita (≤ 90 días; 98 AD, 144 CN; 125 A+, 117 A−), rígido intra-sujeto AV45→FDG y,
   para ~29 000 puntos del cerebro de la plantilla (rejilla de 4 mm), distancia entre su posición según el
   registro FDG y según el registro AV45 → `qc/paired_consistency_summary.csv`.

Resultados (mediana de la discrepancia media por sujeto):

| Plantilla AV45 | Todos | AD vs CN | A+ vs A− |
|---|---|---|---|
| **PET (elegida)** | 4.34 mm | 4.35 vs 4.33 mm, p = 0.63, r_rb = −0.04 | 4.36 vs 4.32 mm, p = 0.18, r_rb = −0.10 |
| AV45 del estudio | 3.85 mm | 4.41 vs 3.48 mm, p = 2×10⁻¹⁸, r_rb = −0.66 | 4.26 vs 3.44 mm, p = 4×10⁻¹⁵, r_rb = −0.58 |

(Percentil 95: PET 8.38 mm, AD vs CN 8.38 vs 8.36 mm, p = 0.44; A+ vs A− 8.65 vs 7.88 mm, p = 0.007,
r_rb = −0.20. AV45 del estudio: 7.02 mm, AD vs CN 8.00 vs 6.36 mm, p = 3×10⁻¹⁷.)

Además, con la plantilla AV45 el SUVR cortical medio se acercaba entre grupos (AD 1.38→1.25; CN 0.97→1.19):
la deformación SyN hacia una plantilla promedio absorbía parte de la señal patológica.
Conclusión: la plantilla AV45 reduce el error medio pero lo hace dependiente del diagnóstico y del estatus
amiloide y atenúa el contraste biológico; la plantilla PET común da un error de registro similar en AD y CN.

Métricas por imagen (`registration_bias.py` → `qc/registration_bias.csv`: fracción de señal en cerebro,
|log det J| de SyN, movimiento) difieren entre grupos también en FDG; reflejan biología (atrofia, movimiento,
patrón de captación) y no se usan como evidencia de error de registro.

## Salidas (por scan)
`processed/<TRACER>/<SUJETO>/<IMAGE_ID>/`
- `pet_mni.nii.gz`: PET estático en espacio plantilla (sin SUVR)
- `pet_mni_suvr_brain_smooth.nii.gz`: **entrada de la CNN**
- `xfm_*`: transformaciones de ANTs
- `pet_mni_suvr.nii.gz`: SUVR sin máscara ni suavizado
- `preproc_log.json`: parámetros, plantilla usada, frames, movimiento, fabricante/modelo, SUVR cortical,
  estatus amiloide (AV45), |log det J| y métricas de QC

## Diferencias con el pipeline original (para la respuesta a R1-7)
| Aspecto | Original (inferido de los volúmenes) | v2 |
|---|---|---|
| Orden máscara/suavizado | FDG: suavizado → máscara (borde abrupto). AV45: máscara → suavizado | Máscara → suavizado en **ambos** |
| Espacio de la máscara | Plantilla (el texto decía "espacio del paciente") | Plantilla (documentado) |
| Regiones de referencia | No conservadas | VOIs estándar de GAAIN/Centiloid |
| Frames AV45 | 5 scans usaron series *Early* | Solo series tardías (50–70 min) |
| Parámetros de registro | No conservados | Documentados arriba, con semilla fija |

## Texto propuesto para Métodos (inglés)
> All PET images were reprocessed with a single, fully scripted pipeline (ANTsPy, version reported in the
> repository). DICOM images were converted with dcm2niix. For dynamic acquisitions, frames covering the
> last 30 min (FDG, 30–60 min post-injection) or 20 min (florbetapir, 50–70 min post-injection) were rigidly
> realigned to their mean (Mattes mutual information) and averaged. Static images were registered directly
> to a PET template in MNI space (200 × 215 × 180 voxels, 1 mm isotropic) using center-of-mass
> initialization followed by rigid, affine and symmetric normalization (SyN) transformations with Mattes
> mutual information; the same PET template was used for both tracers. To test for amyloid-status-dependent
> registration error, we compared, in 242 participants with FDG and florbetapir scans from the same visit,
> the positions assigned to the same template points by the FDG and the florbetapir registrations (after
> rigid intra-subject alignment). The median discrepancy was 4.3 mm and did not differ between AD and CN
> (p = 0.63) or between amyloid-positive and -negative participants (p = 0.18). A study-specific
> florbetapir template, built from equal numbers of amyloid-positive and -negative scans, was evaluated as an
> alternative and rejected because it made the discrepancy diagnosis-dependent (AD 4.4 vs CN 3.5 mm,
> p < 0.001) and attenuated cortical SUVR differences between groups.
> SUVR images were obtained by dividing each voxel by the mean uptake within the
> GAAIN Centiloid pons (FDG) or whole-cerebellum (florbetapir) volumes of interest. A binary brain mask in
> template space was then applied, followed by a 6 mm FWHM isotropic Gaussian kernel; the same order of
> operations was used for both tracers. Registration quality was checked visually and with image-based
> metrics.

## Pendiente de decidir
- Umbral de QC para excluir registros fallidos (se fijará tras revisar la distribución de `qc_corr_template`).
- Si la CNN debe seguir aplicando `ScaleIntensity` (R1-8c) o usar el SUVR directamente.
