-- ArogyaMitra | MySQL 8.0+ | initial schema, non-destructive
CREATE DATABASE IF NOT EXISTS arogyamitra CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE arogyamitra;

CREATE TABLE IF NOT EXISTS users (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
 full_name VARCHAR(150) NOT NULL, email VARCHAR(254) NOT NULL UNIQUE,
 password_hash VARCHAR(255) NOT NULL, phone VARCHAR(20),
 role ENUM('patient','caregiver','doctor','admin','health_officer') NOT NULL DEFAULT 'patient',
 preferred_language ENUM('en','ml') DEFAULT 'en', is_active BOOLEAN DEFAULT TRUE,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS patients (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
 user_id BIGINT UNSIGNED NOT NULL UNIQUE, date_of_birth DATE,
 sex ENUM('female','male','other','unknown') DEFAULT 'unknown',
 blood_group VARCHAR(5), district VARCHAR(80),
 FOREIGN KEY (user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS medical_history (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 category ENUM('condition','allergy','surgery','medication','other') NOT NULL,
 description TEXT NOT NULL, recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY (patient_id) REFERENCES patients(id)
);
CREATE TABLE IF NOT EXISTS diseases (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, name VARCHAR(200) NOT NULL UNIQUE,
 name_ml VARCHAR(200), dataset_code VARCHAR(150) UNIQUE, description TEXT
);
CREATE TABLE IF NOT EXISTS symptoms (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, name VARCHAR(255) NOT NULL,
 name_ml VARCHAR(255), evidence_code VARCHAR(100) UNIQUE, value_type VARCHAR(30)
);
CREATE TABLE IF NOT EXISTS assessments (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 chief_complaint TEXT, age_years SMALLINT UNSIGNED, model_version VARCHAR(100),
 urgency ENUM('unknown','routine','urgent','emergency') DEFAULT 'unknown',
 status ENUM('draft','completed','cancelled') DEFAULT 'draft',
 safety_message TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY (patient_id) REFERENCES patients(id), INDEX(patient_id,created_at)
);
CREATE TABLE IF NOT EXISTS assessment_symptoms (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, assessment_id BIGINT UNSIGNED NOT NULL,
 symptom_id BIGINT UNSIGNED NOT NULL, answer_state ENUM('present','absent','unknown') NOT NULL,
 answer_value JSON, duration_hours DECIMAL(10,2),
 UNIQUE(assessment_id,symptom_id), FOREIGN KEY (assessment_id) REFERENCES assessments(id),
 FOREIGN KEY (symptom_id) REFERENCES symptoms(id)
);
CREATE TABLE IF NOT EXISTS predictions (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, assessment_id BIGINT UNSIGNED NOT NULL,
 disease_id BIGINT UNSIGNED NOT NULL, model_score DECIMAL(8,7), rank_position SMALLINT UNSIGNED,
 explanation JSON, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 CHECK(model_score BETWEEN 0 AND 1), UNIQUE(assessment_id,disease_id),
 FOREIGN KEY (assessment_id) REFERENCES assessments(id), FOREIGN KEY (disease_id) REFERENCES diseases(id)
);
CREATE TABLE IF NOT EXISTS chatbot_sessions (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, user_id BIGINT UNSIGNED NOT NULL,
 assessment_id BIGINT UNSIGNED, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(user_id) REFERENCES users(id), FOREIGN KEY(assessment_id) REFERENCES assessments(id)
);
CREATE TABLE IF NOT EXISTS chatbot_messages (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, session_id BIGINT UNSIGNED NOT NULL,
 sender ENUM('user','assistant') NOT NULL, message TEXT NOT NULL, source_references JSON,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(session_id) REFERENCES chatbot_sessions(id)
);
CREATE TABLE IF NOT EXISTS medical_cards (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL UNIQUE,
 emergency_notes TEXT, emergency_contact_name VARCHAR(150), emergency_contact_phone VARCHAR(20),
 updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
 FOREIGN KEY(patient_id) REFERENCES patients(id)
);
CREATE TABLE IF NOT EXISTS family_members (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 name VARCHAR(150) NOT NULL, relationship VARCHAR(80), phone VARCHAR(20),
 linked_user_id BIGINT UNSIGNED, sos_enabled BOOLEAN DEFAULT FALSE,
 FOREIGN KEY(patient_id) REFERENCES patients(id), FOREIGN KEY(linked_user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS caregiver_access (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 caregiver_user_id BIGINT UNSIGNED NOT NULL, permissions JSON,
 status ENUM('pending','granted','revoked') DEFAULT 'pending', granted_at DATETIME, expires_at DATETIME,
 UNIQUE(patient_id,caregiver_user_id), FOREIGN KEY(patient_id) REFERENCES patients(id),
 FOREIGN KEY(caregiver_user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS hospitals (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, name VARCHAR(255) NOT NULL,
 address TEXT, district VARCHAR(80), latitude DECIMAL(9,6), longitude DECIMAL(9,6),
 phone VARCHAR(30), emergency_available BOOLEAN NULL, source VARCHAR(100), external_id VARCHAR(150),
 verified_at DATETIME, UNIQUE(source,external_id), INDEX(district)
);
CREATE TABLE IF NOT EXISTS emergency_alerts (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 assessment_id BIGINT UNSIGNED, latitude DECIMAL(9,6), longitude DECIMAL(9,6),
 status ENUM('created','acknowledged','resolved','cancelled') DEFAULT 'created',
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(patient_id) REFERENCES patients(id),
 FOREIGN KEY(assessment_id) REFERENCES assessments(id)
);
CREATE TABLE IF NOT EXISTS emergency_notifications (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, alert_id BIGINT UNSIGNED NOT NULL,
 family_member_id BIGINT UNSIGNED NOT NULL, status ENUM('pending','sent','failed','delivered') DEFAULT 'pending',
 sent_at DATETIME, FOREIGN KEY(alert_id) REFERENCES emergency_alerts(id), FOREIGN KEY(family_member_id) REFERENCES family_members(id)
);
CREATE TABLE IF NOT EXISTS episodes (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 assessment_id BIGINT UNSIGNED, title VARCHAR(200) NOT NULL, started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
 ended_at DATETIME, status ENUM('active','closed') DEFAULT 'active',
 FOREIGN KEY(patient_id) REFERENCES patients(id), FOREIGN KEY(assessment_id) REFERENCES assessments(id)
);
CREATE TABLE IF NOT EXISTS episode_events (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, episode_id BIGINT UNSIGNED NOT NULL,
 author_user_id BIGINT UNSIGNED NOT NULL, event_type VARCHAR(50) NOT NULL, notes TEXT,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(episode_id) REFERENCES episodes(id),
 FOREIGN KEY(author_user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS caregiver_handovers (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, episode_id BIGINT UNSIGNED NOT NULL,
 from_user_id BIGINT UNSIGNED NOT NULL, to_user_id BIGINT UNSIGNED NOT NULL, notes TEXT,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, acknowledged_at DATETIME,
 FOREIGN KEY(episode_id) REFERENCES episodes(id), FOREIGN KEY(from_user_id) REFERENCES users(id), FOREIGN KEY(to_user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS recovery_logs (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, episode_id BIGINT UNSIGNED NOT NULL,
 symptom_severity TINYINT UNSIGNED, temperature_c DECIMAL(4,1), notes TEXT,
 recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, CHECK(symptom_severity BETWEEN 0 AND 10),
 FOREIGN KEY(episode_id) REFERENCES episodes(id)
);
CREATE TABLE IF NOT EXISTS prescriptions (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 episode_id BIGINT UNSIGNED, private_file_key VARCHAR(255), extracted_text LONGTEXT,
 prescribed_on DATE, review_status ENUM('unreviewed','confirmed','rejected') DEFAULT 'unreviewed',
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(patient_id) REFERENCES patients(id), FOREIGN KEY(episode_id) REFERENCES episodes(id)
);
CREATE TABLE IF NOT EXISTS prescription_items (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, prescription_id BIGINT UNSIGNED NOT NULL,
 medicine_name VARCHAR(255) NOT NULL, dosage_text VARCHAR(150), frequency_text VARCHAR(150), duration_text VARCHAR(100),
 FOREIGN KEY(prescription_id) REFERENCES prescriptions(id)
);
CREATE TABLE IF NOT EXISTS lab_reports (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 private_file_key VARCHAR(255), extracted_text LONGTEXT, report_date DATE,
 review_status ENUM('unreviewed','confirmed','rejected') DEFAULT 'unreviewed',
 FOREIGN KEY(patient_id) REFERENCES patients(id)
);
CREATE TABLE IF NOT EXISTS lab_results (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, report_id BIGINT UNSIGNED NOT NULL,
 test_name VARCHAR(200) NOT NULL, result_text VARCHAR(200), unit VARCHAR(50), reference_range VARCHAR(150),
 FOREIGN KEY(report_id) REFERENCES lab_reports(id)
);
CREATE TABLE IF NOT EXISTS diet_plans (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 plan_date DATE NOT NULL, meals JSON NOT NULL, source_references JSON, notes TEXT,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(patient_id) REFERENCES patients(id)
);
CREATE TABLE IF NOT EXISTS reminders (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 prescription_item_id BIGINT UNSIGNED, title VARCHAR(200) NOT NULL, scheduled_at DATETIME NOT NULL,
 status ENUM('pending','completed','missed','cancelled') DEFAULT 'pending',
 FOREIGN KEY(patient_id) REFERENCES patients(id), FOREIGN KEY(prescription_item_id) REFERENCES prescription_items(id), INDEX(status,scheduled_at)
);
CREATE TABLE IF NOT EXISTS doctor_summaries (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 episode_id BIGINT UNSIGNED, summary TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(patient_id) REFERENCES patients(id), FOREIGN KEY(episode_id) REFERENCES episodes(id)
);
CREATE TABLE IF NOT EXISTS districts (
 id SMALLINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, name VARCHAR(80) NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS disease_surveillance (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, district_id SMALLINT UNSIGNED NOT NULL,
 disease_id BIGINT UNSIGNED NOT NULL, period_start DATE NOT NULL, period_end DATE NOT NULL,
 reported_cases INT UNSIGNED NOT NULL, reported_deaths INT UNSIGNED, source VARCHAR(255) NOT NULL,
 CHECK(period_end >= period_start), UNIQUE(district_id,disease_id,period_start,period_end,source),
 FOREIGN KEY(district_id) REFERENCES districts(id), FOREIGN KEY(disease_id) REFERENCES diseases(id)
);
CREATE TABLE IF NOT EXISTS weather_records (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, district_id SMALLINT UNSIGNED NOT NULL,
 observation_date DATE NOT NULL, latitude DECIMAL(9,6) NOT NULL, longitude DECIMAL(9,6) NOT NULL,
 temperature_avg DECIMAL(5,2), temperature_max DECIMAL(5,2), temperature_min DECIMAL(5,2),
 humidity DECIMAL(5,2), rainfall_mm DECIMAL(9,3), source VARCHAR(100) NOT NULL,
 UNIQUE(district_id,observation_date,latitude,longitude,source), FOREIGN KEY(district_id) REFERENCES districts(id)
);
CREATE TABLE IF NOT EXISTS outbreak_predictions (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, district_id SMALLINT UNSIGNED NOT NULL,
 disease_id BIGINT UNSIGNED NOT NULL, forecast_start DATE NOT NULL, forecast_end DATE NOT NULL,
 predicted_cases DECIMAL(12,2), risk_level ENUM('low','medium','high','unknown') DEFAULT 'unknown',
 model_version VARCHAR(100) NOT NULL, generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(district_id) REFERENCES districts(id), FOREIGN KEY(disease_id) REFERENCES diseases(id)
);
CREATE TABLE IF NOT EXISTS feedback (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, user_id BIGINT UNSIGNED NOT NULL,
 assessment_id BIGINT UNSIGNED, rating TINYINT UNSIGNED, comments TEXT,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, CHECK(rating BETWEEN 1 AND 5),
 FOREIGN KEY(user_id) REFERENCES users(id), FOREIGN KEY(assessment_id) REFERENCES assessments(id)
);
CREATE TABLE IF NOT EXISTS audit_logs (
 id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY, actor_user_id BIGINT UNSIGNED,
 action VARCHAR(100) NOT NULL, resource_type VARCHAR(80), resource_id BIGINT UNSIGNED,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(actor_user_id) REFERENCES users(id)
);
INSERT IGNORE INTO districts(name) VALUES ('Thiruvananthapuram'),('Kollam'),('Pathanamthitta'),('Alappuzha'),('Kottayam'),('Idukki'),('Ernakulam'),('Thrissur'),('Palakkad'),('Malappuram'),('Kozhikode'),('Wayanad'),('Kannur'),('Kasaragod');
SHOW TABLES;
