# Architecture

## System Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        A[("California Housing<br/>sklearn built-in")] --> B["Raw Dataset Builder<br/>(noise injection)"]
        B --> C[("data/raw/<br/>housing_raw.csv")]
    end

    subgraph "Configuration Layer"
        D["config.yaml<br/>(all thresholds)"]
    end

    subgraph "Processing Pipeline"
        C --> E1["Stage 1: EDA"]
        E1 --> E2["Stage 2: Missing Values"]
        E2 --> E3["Stage 3: Outliers"]
        E3 --> E4["Stage 4: Feature Engineering"]
        E4 --> E5["Stage 5: Encoding"]
        E5 --> E6["Stage 6: Multicollinearity"]
        E6 --> E7["Stage 7: Scaling"]
        E7 --> E8["Stage 8: Validation"]
    end

    subgraph "Output Layer"
        E8 --> F1["outputs/plots/<br/>19+ PNG charts"]
        E8 --> F2["outputs/reports/<br/>8 Markdown + CSV"]
        E8 --> F3["outputs/final_dataset/<br/>CSV + XLSX"]
    end

    subgraph "Presentation Layer"
        G1["app.py<br/>Streamlit Dashboard"]
        G2["main.py<br/>CLI Runner"]
    end

    D -.->|configures| E1
    D -.->|configures| E2
    D -.->|configures| E3
    D -.->|configures| E4
    D -.->|configures| E5
    D -.->|configures| E6
    D -.->|configures| E7
    D -.->|configures| E8

    G1 -->|executes| C
    G2 -->|executes| C
```

## Data Flow Diagram

```mermaid
flowchart LR
    RAW["Raw Data<br/>20,640 × 10<br/>~7,800 nulls"]
    MV["After Missing<br/>Treatment<br/>0 nulls"]
    OUT["After Outlier<br/>Treatment<br/>Winsorized"]
    FE["After Feature<br/>Engineering<br/>+5 features"]
    ENC["After Encoding<br/>All numeric"]
    MC["After Multicol<br/>Reduction<br/>Redundant dropped"]
    SC["After Scaling<br/>Normalised"]
    VAL["Validated<br/>ML-Ready<br/>7/7 checks pass"]

    RAW -->|"Drop / Median / KNN"| MV
    MV -->|"numpy.clip()"| OUT
    OUT -->|"Ratio / Log / Bin"| FE
    FE -->|"OHE / Label"| ENC
    ENC -->|"Drop |r|>0.80"| MC
    MC -->|"Std / MinMax"| SC
    SC -->|"7 quality checks"| VAL
```

## Pipeline Flow Diagram

```mermaid
graph TD
    START([Start]) --> LOAD["Load Config<br/>config.yaml"]
    LOAD --> BUILD["Build Dataset<br/>Inject noise"]
    BUILD --> S1["Stage 1<br/>EDA"]
    S1 --> S2["Stage 2<br/>Missing Values"]
    S2 --> S2D{{"Missing %?"}}
    S2D -->|"< 5%"| S2A["Drop rows"]
    S2D -->|"5-20%"| S2B["Median/Mode"]
    S2D -->|"> 20%"| S2C["KNNImputer"]
    S2A --> S3
    S2B --> S3
    S2C --> S3
    S3["Stage 3<br/>Outlier Treatment"]
    S3 --> S3D{{"Detection"}}
    S3D -->|"IQR"| S3A["Q1-1.5×IQR to Q3+1.5×IQR"]
    S3D -->|"Z-Score"| S3B["|z| > 3"]
    S3A --> S3C["Winsorize<br/>numpy.clip()"]
    S3B --> S3C
    S3C --> S4["Stage 4<br/>Feature Engineering"]
    S4 --> S5["Stage 5<br/>Encoding"]
    S5 --> S6["Stage 6<br/>Multicollinearity"]
    S6 --> S7["Stage 7<br/>Scaling"]
    S7 --> S8["Stage 8<br/>Validation"]
    S8 --> EXPORT["Export<br/>CSV + XLSX"]
    EXPORT --> DONE([Complete])
```

## Module Dependency Diagram

```mermaid
graph LR
    subgraph "Entry Points"
        APP["app.py"]
        MAIN["main.py"]
    end

    subgraph "Core Modules (src/)"
        UTILS["utils.py"]
        EDA["eda.py"]
        MV["missing_values.py"]
        OL["outliers.py"]
        FE["feature_engineering.py"]
        EN["encoding.py"]
        MC["multicollinearity.py"]
        SC["scaling.py"]
        VA["validation.py"]
    end

    subgraph "External Libraries"
        PD["pandas"]
        NP["numpy"]
        SK["scikit-learn"]
        SP["scipy"]
        ST["streamlit"]
        PX["plotly"]
        YA["pyyaml"]
    end

    APP --> ST
    APP --> PX
    APP --> PD
    APP --> NP
    APP --> SK

    MAIN --> EDA
    MAIN --> MV
    MAIN --> OL
    MAIN --> FE
    MAIN --> EN
    MAIN --> MC
    MAIN --> SC
    MAIN --> VA
    MAIN --> UTILS

    EDA --> UTILS
    MV --> UTILS
    OL --> UTILS
    FE --> UTILS
    EN --> UTILS
    MC --> UTILS
    SC --> UTILS
    VA --> UTILS

    UTILS --> YA
    EDA --> PD
    MV --> SK
    OL --> SP
    SC --> SK
    EN --> SK
```

## Design Decisions

### Why Config-Driven?
Hardcoded thresholds create maintenance debt. By centralising all parameters in `config.yaml`, the pipeline can be adapted to any dataset by changing a single file — no code modifications required.

### Why Two Interfaces?
- **Dashboard** (app.py): for exploration, parameter tuning, and presentation
- **CLI** (main.py): for batch processing, automation, and CI/CD integration

### Why Winsorization Over Row Deletion?
Deleting outlier rows reduces sample size and can introduce selection bias. Winsorization preserves the dataset size while capping extreme values at statistically defensible boundaries.

### Why Separate Detection and Treatment?
IQR and Z-Score detect outliers differently. Comparing both methods provides stronger evidence. Treatment (Winsorization) is applied using IQR boundaries because they are distribution-agnostic.
