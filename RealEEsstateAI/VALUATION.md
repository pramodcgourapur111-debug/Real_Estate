# Property valuation data and model

## Dataset administration

The authenticated Admin Portal is the source of truth for property-sale records.
Open **Valuation Dataset** to upload one or more CSV files, preview row-level
validation results, and confirm an import. Imports are saved to
`property_sales.sqlite3`; they are not browser-session data. CSV verification
claims are never treated as approval. Structurally valid records enter the
pending queue, where an administrator must review the source and evidence
reference and approve each completed sale. Rejected, pending, duplicate, and
outdated records are retained separately and are excluded from model training.

Authenticated users can also open **Nearby Properties & Land for Sale →
Dataset Listings (Internal) → Submit a completed property sale for review**.
Direct submissions collect a unique transaction reference, location, standard
property type, square-foot areas, bedrooms where applicable, INR sale price,
transaction date, source, evidence reference, and at least one PDF/JPEG/PNG
supporting file. The database enforces a 10 MB per-file and 25 MB per-submission
limit and validates the file signature. Files are stored as database BLOBs, not
in a public/static directory. Users can see their own submission status.

Administrators can review and download attached evidence in the pending queue.
Approval is blocked unless at least one supporting file is attached and the
reviewer confirms review; CSV imports without files can receive evidence in the
review screen. Approvals and rejections record the administrator and timestamp
and trigger a Streamlit rerun, which recalculates counts and model readiness.
Evidence uploads are not malware-scanned or encrypted at rest by this local
application. Upload redacted documents only, and restrict access to the
application directory, SQLite database, and its backups on the host.

The database is authoritative. `properties.csv` is reserved for the explicitly
synthetic demonstration dataset and is never imported as verified sales. The
application skips that file during legacy migration. Approved production sales
are exported separately to `verified_property_sales.csv`, so administrator
approval cannot overwrite the demo dataset. A non-demo legacy CSV is imported
once on application startup; even rows previously marked `verified_sale=true`
remain pending until an administrator reviews them. Subsequent CSV additions
should be uploaded through the Admin Portal.

The dashboard reports submitted, approved, pending, rejected, duplicate,
outdated, and INR row counts, plus how many valid approved sales remain to reach
the 50-record threshold. It also
provides import history, administrative audit events, approved CSV downloads,
database backups, backup restoration, and model retraining. Corrected rejected
records can be re-uploaded; the rejected original remains in the audit history.
Use **Download latest database backup** or **Create recovery backup now** to
preserve the SQLite dataset. Restoring a backup replaces the current transaction
database after taking a fresh backup.

## Transaction schema and validation

The canonical CSV retains the existing application columns and adds
`bhk_configuration`, `address`, `state`, `district`, `taluk`, `pincode`,
`land_area_sqft`, construction quality, condition, furnishing, parking, and
verification fields. `transaction_id` is accepted as an alias for the existing
unique `listing_id`; `sale_price_inr` is accepted as an alias for `price_inr`.

Each training-eligible sale must have:

- A unique transaction reference (`listing_id` or `transaction_id`)
- Property type and BHK/bedroom configuration where applicable
- Address, locality, city, state, and a valid six-digit PIN code. District and
  taluk are recommended and missing district is flagged for geographic review
- Positive built-up area for built properties, or positive land area for
  residential plots and agricultural land. Carpet area is optional; when
  supplied, it cannot exceed built-up area
- A positive sale price and an explicit `currency=INR`
- A sale date no more than five years old and not in the future
- A documented source and verification evidence/reference
- An administrator-approved verification status

The system reports a reason for rejected records. It rejects missing required
fields, invalid measurements or dates, non-INR values, duplicate transaction
IDs, conflicting reuse of an ID, and unverified claims. Price per square foot is
derived from the recorded INR sale price and built-up area (or land area for
land categories) when it is absent. If an uploaded rate differs from the
computed rate by more than 10%, the transaction receives a manual review flag
rather than being silently normalized.
This derived figure is a calculation, not an additional observed transaction.

The pipeline checks the supplied provenance fields and normalizes recognized
area units to square feet, Karnataka district aliases, and common property/city
category aliases. Residential plots and agricultural land use land area as the
valuation-area basis; homes use built-up area. Construction quality, condition,
furnishing, parking, district, taluk, PIN, and coordinates are retained as
model inputs when supplied. Unsupported units are flagged rather than guessed.
It cannot independently authenticate a
deed or establish the truth of a source. The administrator must confirm the
completed sale against an authorized source and enter an appropriate redacted
evidence reference. Do not upload unredacted personal data, names, or phone
numbers. Broker asking prices are not completed transactions and must not be
approved as sale records.

The persistent database currently contains one legacy transaction awaiting
administrator evidence review; it does not count as an approved sale.
`properties.csv` contains synthetic demonstration rows, all marked unverified,
and must not be used by the production model. `sample_properties.csv` and
`sample_land_schema.csv` are also not verified home-sale sources. No sample or
fabricated sales are promoted to production.

## Valuation readiness and model training

Home valuation is disabled unless at least 50 records pass validation, are
administrator-approved, and a model successfully trains on that exact dataset.
The application reads only these approved records from the persistent database.
If training fails, the public valuation remains disabled and the error is shown
to the administrator; there is no placeholder or random estimate.

When the threshold is met, the pipeline reserves the latest transaction dates
as a chronological holdout, compares Random Forest, Extra Trees, Gradient
Boosting, and XGBoost using district-grouped folds (or a time-ordered fallback
when there are too few districts), and selects by geographic-fold MAE. It
reports holdout MAE, RMSE, MAPE, and R², plus actual holdout metrics by district
and property category. The selected model is then fitted on all qualifying
approved sales and saved with the dataset fingerprint and residual interval.
The artifact is rejected if the time holdout has MAPE above 60%, normalized MAE
above 40%, R² below -0.25, fails to beat a median-price baseline, or has
prediction spread below 5% of the observed target spread. These are conservative
activation safeguards, not claims of market accuracy; they should be revisited
only against representative genuine-sale holdouts.
The Admin Portal also shows all 31 Karnataka districts, their approved-sale
counts, submitted-data missingness, model version, training timestamp, and
evaluation results. District-specific metrics only appear when those districts
occur in the held-out records; no coverage or accuracy is inferred for absent
districts.

Inference requires explicit state, district, city, locality, built-up area,
bedrooms, bathrooms, and property age. It is withheld when fewer than ten
approved training sales support the requested property-type/district segment.
The Admin Portal's estimator diagnostics display the original and transformed
inputs only after dataset and model readiness pass.

The SQLite database stores transaction-specific fields in JSON payloads, so
adding location/property attributes is an additive payload change rather than a
table rebuild. Dataset schema version 2 is recorded in `dataset_meta`; existing
records are preserved and are not auto-approved or rewritten. Legacy records
without district remain eligible if they pass the prior transaction checks,
but their missing district is flagged and they do not increase Karnataka
district coverage. The application only loads a model whose currency, feature
schema version, feature order, training count, and dataset fingerprint match
the approved records. Synthetic-demo and obsolete artifacts are rejected. The
Admin Portal can retrain the model after additional approvals.
Artifacts saved with a different scikit-learn version are rejected; a production
artifact is rebuilt only after the 50-record approved-data gate passes. The
separate synthetic demo requires an explicit `python train_model.py` run and
cannot enable production valuation.

From `RealEEsstateAI`:

```powershell
streamlit run app.py
```

Train through **Admin Portal → Valuation Dataset → Train / retrain valuation
model**. The optional CLI uses a CSV that must already contain only
administrator-approved records:

```powershell
python price_model.py --data verified_property_sales.csv --force-retrain
```

Focused checks:

```powershell
python -m pytest test_price_model.py test_property_dataset.py -q
python test_apptest.py
```

The estimator is a statistical estimate trained on validated sale prices. Any
price interval is based on held-out model residuals and is not a guaranteed
market-price interval.

## Interactive Indian-market estimate

The interactive home and land estimate uses the indicative INR-per-square-foot
city/locality rates in `valuation_engine.py`; it does not use USD sale prices
or apply an exchange-rate conversion to the estimate. Indian city and locality
matching is normalized for common aliases. Locations explicitly identified
outside India are not estimated by this India-only rate engine. These rounded
rate tables are guidance, not verified transaction data or a formal appraisal;
add validated local sales before relying on an estimate.

Land rates use the existing locality/city residential rate table with its
explicit 0.70 indicative land factor and plot-specific adjustments. An unknown
city does not receive a generic rate: the app asks for a supported city or
verified local comparables. If geocoding is unavailable, users can enter city,
locality, state, and optional coordinates manually; coordinates are not
required for a city/locality rate estimate.

The 1.5 km micro-location score is optional. Overpass requests use separate
connection/read timeouts, bounded retries for rate limits and transient server
errors, an alternate public endpoint, and an in-process six-hour cache. If
amenity lookup fails or coordinates are unavailable, the score is marked
unavailable and omitted from land adjustments; plot valuation remains usable.

The public homepage estimator uses the verified-sale model when it is ready;
otherwise it provides a clearly labeled indicative rate-table estimate for
apartments, independent houses, villas, builder floors, penthouses, commercial
buildings, shops/offices, and industrial buildings. Categories without their
own rate table explicitly use the apartment benchmark without an unverified
type premium or discount. Residential, commercial, industrial, and agricultural
plots use positive plot area through the indicative land-rate engine and do not
require built-up area. Building estimates require positive built-up area.

Production readiness counts only administrator-approved records that pass
currency, date, location, transaction, price, and area validation. Pending
claims are shown separately and never count toward the 50-sale minimum.
Readiness is recalculated from the transaction store after approval; no
transaction is automatically approved to meet the threshold.

## Synthetic demonstration price model

The attached Bengaluru CSV is explicitly labeled synthetic and has
`is_verified=false`. It is stored as `properties.csv` but remains separate from
the persistent verified-sales database and production valuation model. Its
predictions must not be described or used as verified market valuations. The ResNet-18
image-analysis workflow is separate and is not trained by this tabular CSV.
The Karnataka demonstration import is also stored under `demo_data/` with each
row marked `SYNTHETIC_NOT_VERIFIED`; its feature-mapped rows are appended to
`properties.csv` with `is_verified=false`. Neither dataset contributes to
production readiness or the 50 approved-sale threshold.

The demo pipeline uses a train/test split, median imputation for numeric
features, most-frequent imputation and one-hot encoding for categorical
features, and a `RandomForestRegressor`. It reports holdout MAE, RMSE, and R².
The loader accepts only artifacts tagged
`synthetic_demonstration_only`.

From `RealEEsstateAI`, train the isolated demo model using `properties.csv`:

```powershell
python train_model.py
```

The model is saved to `models/property_model.pkl`. A standalone demonstration
prediction can be run with:

```powershell
python predict_price.py --city Bengaluru --locality Whitefield --property-type Apartment --area-sqft 1200 --bedrooms 2 --bathrooms 2 --balconies 1 --floor-number 2 --total-floors 10 --property-age-years 5 --furnishing Semi-Furnished --parking-spaces 1
```

The Valuation tab also has a separately labeled synthetic-demo form. Its model
does not enable the verified-sale estimator or affect the 50-record production
readiness threshold.

## Image analysis

The photo workflow uses the locally cached pretrained ResNet-18 ImageNet model
for general object labels and computes image clarity/lighting measurements.
ImageNet is not a property-condition detector: its generic object labels do
not verify room, finish, defect, or amenity details. In the photo valuation
workflow, the measured visual-quality score is passed to the production
prediction, but it affects the estimate only when the active verified-sales
model was trained with that feature. Otherwise the estimate uses structured
property facts and photos remain supplemental evidence. The score describes
photo clarity and lighting, not property condition, and is not a measurement of
floor area. Estimating dimensions from a photo requires a known scale or depth
data and a separately validated measurement model; the current app does not
provide that capability.

## Explainability, comparable evidence, and broker tools

The production valuation report can show local TreeSHAP feature impacts, a
local-comparable confidence score based on exact-locality transaction density
and price-rate dispersion, the model's held-out residual interval, up to five
approved comparable transactions, and a map. If coordinates are missing,
comparable map markers are explicitly described as approximate locality-level
pins at the selected target location. All of these helpers use the approved
transaction store only.
The local evidence percentage is a transparent heuristic score, not a
calibrated probability of accuracy.

Broker batch CSV rows are never valued unless both global production readiness
and at least 50 approved transactions in the exact requested city/locality pass.
Rows that do not pass retain an explicit status and blank estimate fields.

The acquisition calculator converts carpet and super built-up areas and
calculates stamp duty and registration only after the user enters and confirms
the current rates for the selected state. Rates are not hard-coded because they
vary by location, property, purchaser, and policy date. Under-construction GST
is shown at the requested 5% assumption; ready-to-move GST is 0%. Verify tax
rules with current official sources before relying on the output.

The client appraisal PDF contains the property summary, estimate band,
confidence, feature impacts, available approved comps, and confirmed buyer-cost
inputs. If state rates are not confirmed, it explicitly says acquisition costs
were not calculated.

Room classification, condition scoring, amenity/defect detection, and visual
price modifiers remain disabled. The available ResNet-18 is a generic ImageNet
model and there is no labeled real-estate image training set or validated
calibration data in the repository. Photos therefore remain supplemental
evidence and do not alter production predictions.

## Land valuations

Land valuations require a separately trained model built from verified,
recent INR land-sale records. A legacy land model marked as synthetic is
rejected. Do not use the generated sample-land records as a valuation dataset.

The land valuation report separates the base value from image-derived
information. Entered plot facts and the indicative market rate produce the
base value. Plot photographs are stored as content-hashed records linked to
one pending transaction. An administrator must review and approve each
photo-to-sale association, then explicitly authorize structured vision
analysis before that transaction can be approved. Failed or missing analysis
does not enter the image dataset.

The image model uses only verified land sales with approved photo links and
stored semantic observations from one vision-model version. At least 100
eligible sales are required, split chronologically into 60% training, 20%
validation, and 20% latest unseen test records. Complete transactions stay in
one split. Duplicate transaction IDs and reused image hashes are excluded. It
compares INR MAE, RMSE, MAPE, bias, locality, and property-category metrics
against the details-only baseline. The candidate must improve MAE by at least
5% on both validation and test, have a paired-bootstrap 95% confidence interval
for MAE improvement above zero, reduce RMSE on both, and keep absolute test
bias within 5%. These are minimum gates, not a guarantee of generalization.

Passing validation only creates a pending model candidate. A separate
administrator approval is required before the application can load it for
production. Without an approved model, or if the live photo-analysis version
or quality is incompatible, the image price adjustment remains `0%`. No
synthetic or generated sale records are permitted in production calibration.

The optional external vision path requires explicit user consent and uses
`OPENAI_API_KEY`/`OPENAI_VISION_MODEL` environment variables. It returns a
strict, validated observation schema containing visible evidence and
confidence. Missing or invalid fields remain unknown. Ordinary photos do not
establish exact area, boundaries, ownership, exact location, sale price, soil
quality, underground infrastructure, or legal compliance.
