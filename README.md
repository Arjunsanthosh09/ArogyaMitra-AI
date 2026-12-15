<div align="center">

# 🩺 ArogyaMitra AI

### Intelligent Healthcare Assistance for a Healthier Tomorrow

*Artificial Intelligence · Predictive Healthcare · Personalized Health Assistance*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-103E43?style=for-the-badge&logo=flask&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

![Status](https://img.shields.io/badge/Status-Under_Development-168779?style=flat-square)
![Project](https://img.shields.io/badge/Project-MCA_Final_Year-blue?style=flat-square)
![Purpose](https://img.shields.io/badge/Purpose-Academic_Research-orange?style=flat-square)

[Overview](#-overview) • [Features](#-features) • [Architecture](#-system-architecture) • [Installation](#-getting-started) • [Roadmap](#-development-roadmap)

</div>

---

## 🌿 Overview

**ArogyaMitra AI** is an AI-powered healthcare assistance platform under development as an MCA final-year academic project. It aims to bridge the gap between symptom awareness, accessible health information and timely professional care through machine learning, explainable AI and personalized digital health tools.

The central idea is to allow users to describe their symptoms, explore possible health conditions, understand the factors influencing model predictions and access evidence-informed guidance on appropriate next steps.

> **Vision:** Make healthcare information more accessible, understandable and actionable through responsible artificial intelligence.

> [!IMPORTANT]
> This is an academic prototype, not a clinically validated medical device. It does not diagnose diseases, prescribe medication or replace qualified healthcare professionals. Use synthetic or fictional patient data only.

## ✨ Features

| Module | Intended functionality | Status |
| --- | --- | --- |
| 🏠 Public homepage | Responsive healthcare landing page | Foundation built |
| 🔐 Authentication | Registration, login, logout and role-based access | Implementation / testing |
| 📊 Patient dashboard | Personalized account and healthcare workspace | Implementation / testing |
| 👤 Patient profile | Editable personal and medical information | Planned |
| 🧠 AI symptom checker | Ranked possible conditions from symptom inputs | Planned |
| 🔎 Explainable AI | Factors contributing to model predictions | Planned |
| ❓ Adaptive questioning | Relevant follow-up symptom questions and uncertainty handling | Planned |
| 💬 Medical AI chatbot | Retrieval-grounded healthcare information | Planned |
| 🚨 Emergency assistance | Red-flag guidance, emergency contacts and hospital discovery | Planned |
| 💳 Digital medical card | Organized emergency medical information | Planned |
| 👨‍👩‍👧 Family healthcare | Consent-based caregiver and family access | Planned |
| 📋 Health history | Personal health records and assessment history | Planned |
| 📷 Prescription OCR | Extract text for user verification | Planned |
| 🧪 Lab report analysis | Organize results and provide educational explanations | Planned |
| 📈 Recovery monitoring | Track symptoms and recovery progress | Planned |
| 🥗 Diet and nutrition | Evidence-informed general nutrition guidance | Planned |
| 🔔 Health reminders | User-configured health reminders | Planned |
| 🦠 Outbreak intelligence | Regional disease surveillance and forecasting research | Planned |
| 🌐 Multilingual assistance | English, Malayalam and voice accessibility | Planned |
| 🩺 Doctor and admin workspaces | Authorized review and platform management | Planned |

## 🧩 System Architecture

The application follows a modular, server-rendered Flask architecture using Jinja2 templates and direct parameterized MySQL queries. It does not require a separate REST API, ORM or migration framework.

```mermaid
flowchart TD
    A[Patient / Authorized User] --> B[HTML · CSS · JavaScript]
    B --> C[Flask Routes and Jinja2]
    C --> D[Authentication and Authorization]
    D --> E[Application Services]
    E --> F[(MySQL Database)]
    E -. Planned .-> G[ML Prediction Engine]
    E -. Planned .-> H[Medical RAG Engine]
    E -. Planned .-> I[Safety and Triage Rules]
    G --> J[DDXPlus Training Pipeline]
    H --> K[Medical Knowledge Sources]
    I --> L[Care Guidance]
```

## 🤖 Proposed AI Workflow

```mermaid
flowchart TD
    A[Symptom Input] --> B[Input Validation]
    B --> C{Red Flags?}
    C -->|Yes| D[Urgent Care Guidance]
    C -->|No| E[Feature Engineering]
    E --> F[Trained Classification Model]
    F --> G[Calibration and Uncertainty Checks]
    G --> H{Sufficient Information?}
    H -->|No| I[Follow-up Questions or Abstain]
    H -->|Yes| J[Ranked Possible Conditions]
    J --> K[Explainability and Source-backed Information]
    K --> L[Patient-facing Results]
```

The proposed ML pipeline will compare Logistic Regression, Random Forest and XGBoost using held-out evaluation data. Planned evaluation includes macro F1, precision, recall, top-k accuracy, confusion matrices and calibration metrics. Model scores must not be interpreted as clinical diagnostic certainty. Performance on simulated patients does not establish real-world clinical validity.

## 🛠️ Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | HTML5, CSS3, JavaScript, Jinja2, Lucide Icons |
| Backend | Python, Flask |
| Database | MySQL, mysql-connector-python |
| Authentication | Flask-Login, Werkzeug, Flask-WTF, Flask-Limiter |
| Machine learning | Scikit-learn, XGBoost, NumPy, Pandas, SciPy |
| Explainability and evaluation | SHAP, Matplotlib, Seaborn |
| Model persistence | Joblib |
| Knowledge retrieval (planned) | Document parsing, embeddings, vector search, RAG |
| Development | Git, GitHub, VS Code, MySQL Workbench |

## 📚 Datasets & Knowledge Sources

| Source | Proposed purpose |
| --- | --- |
| [DDXPlus](https://github.com/mila-iqia/ddxplus) | Simulated patient data for disease prediction research |
| [MedlinePlus](https://medlineplus.gov/xml.html) | Consumer health information retrieval |
| [ICMR](https://www.icmr.gov.in/) | Standard treatment workflow reference material |
| [WHO](https://www.who.int/) | Basic emergency care reference material |
| [ICMR-NIN](https://www.nin.res.in/) | Nutrition and dietary guidance |
| [Kerala DHS](https://dhs.kerala.gov.in/) | Regional disease surveillance research |
| [NASA POWER](https://power.larc.nasa.gov/) | Historical weather features for outbreak research |
| [OpenStreetMap](https://www.openstreetmap.org/) | Planned hospital location discovery |

DDXPlus contains simulated clinical cases covering 49 conditions and 223 evidence variables. The project will use its official training, validation and test splits and exclude target-derived differential diagnosis information from input features to avoid leakage.

Weather data is intended for population-level outbreak research, not individual disease prediction. Outbreak forecasting requires sufficient matched historical surveillance data.

Datasets and medical documents retain their respective licenses and usage restrictions. Download them from their original sources; do not assume they can be redistributed with this repository.

## 📁 Project Structure

```text
Arogyamitra/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── extensions.py
│   ├── routes/
│   ├── models/
│   ├── services/
│   ├── utils/
│   ├── templates/
│   └── static/
├── datasets/
│   ├── ddxplus/
│   ├── medlineplus/
│   ├── icmr/
│   ├── who/
│   ├── nutrition/
│   ├── outbreak/
│   ├── weather/
│   ├── hospitals/
│   ├── processed/
│   └── custom/
├── ml/
├── trained_models/
├── rag/
├── database/
│   ├── schema.sql
│   └── seed_data.sql
├── instance/
├── tests/
├── references/
├── reports/
├── docs/
├── logs/
├── .env.example
├── .gitignore
├── requirements.txt
├── run.py
└── README.md
```

Some directories are scaffolding for future modules. Local datasets, secrets, private uploads and generated model artifacts may be excluded from version control.

## 🚀 Getting Started

### Prerequisites

- Python 3.11 recommended
- MySQL 8+
- Git
- MySQL Workbench (optional)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Replace the placeholders with the actual repository details.

### 2. Create a virtual environment (Windows CMD)

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

```cmd
copy .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

Configure the local MySQL credentials and generated secret in `.env`. Example configuration (match the keys in the repository's `.env.example`):

```dotenv
SECRET_KEY=replace_with_generated_secret
DB_HOST=localhost
DB_PORT=3306
DB_USER=your_mysql_user
DB_PASSWORD=your_mysql_password
DB_NAME=arogyamitra
```

Never commit the real `.env` file.

### 4. Initialize MySQL

Open `database/schema.sql` in MySQL Workbench and execute it. This project uses a manually managed SQL schema rather than migrations.

```sql
USE arogyamitra;
SHOW TABLES;
```

### 5. Run the application

```cmd
python run.py
```

Open **http://127.0.0.1:5000/** in your browser.

| Page | Local route |
| --- | --- |
| Homepage | `/` |
| Registration | `/register` |
| Login | `/login` |
| Patient dashboard | `/patient/dashboard` |

The authentication routes require the authentication implementation and database setup to be completed. The ML and RAG modules are not required to run the initial web foundation.

## 🖥️ Application Preview

<!-- Add actual screenshots after testing. Example:
![Homepage](docs/screenshots/homepage.png)
![Registration](docs/screenshots/register.png)
![Patient Dashboard](docs/screenshots/dashboard.png)
-->

Screenshots will be added as each module is completed and tested.

## 🔒 Security & Responsible AI

The authentication implementation includes password hashing, CSRF protection, parameterized SQL, role-based route protection and development-mode rate limiting. Production deployment would require additional security testing, HTTPS, robust rate limiting, privacy controls, audit logging and clinical review.

The planned AI system prioritizes uncertainty disclosure, red-flag escalation, source attribution and appropriate professional care. It must not recommend delaying emergency treatment or present model predictions as confirmed diagnoses.

## 🗺️ Development Roadmap

- [x] Project planning and modular architecture
- [x] Initial dataset collection and organization
- [x] MySQL schema design
- [x] Python and Flask environment setup
- [x] Public homepage foundation
- [ ] Complete and test patient authentication and dashboard
- [ ] Patient profile, medical history and digital medical card
- [ ] DDXPlus inspection and preprocessing
- [ ] Model training, evaluation and calibration
- [ ] AI symptom checker and explainability
- [ ] Medical knowledge retrieval and chatbot
- [ ] Emergency and caregiver modules
- [ ] Prescription OCR and laboratory report tools
- [ ] Recovery monitoring, nutrition and reminders
- [ ] Regional outbreak forecasting research
- [ ] Malayalam and voice accessibility
- [ ] Doctor and admin workspaces
- [ ] Integration testing, security review and academic evaluation

## 🎓 Academic Context

Developed as a **Master of Computer Applications (MCA) final-year project**, ArogyaMitra AI explores the intersection of artificial intelligence, healthcare informatics, machine learning, full-stack development and responsible AI.

## 🤝 Contributions

Suggestions, bug reports and constructive technical feedback are welcome through GitHub Issues. Please do not include real patient records, credentials or sensitive health information in issues or pull requests.

## 📄 License

A software license has not yet been specified. Third-party datasets, documents and libraries remain subject to their original terms. Select an appropriate repository license before authorizing reuse or redistribution.

---

<div align="center">

### 💚 Technology with a purpose. Intelligence with responsibility.

**ArogyaMitra AI** · An MCA Final-Year Project

⭐ If you find this project interesting, consider starring the repository.

</div>
