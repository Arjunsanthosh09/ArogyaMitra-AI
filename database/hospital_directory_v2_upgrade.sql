-- Phase 20.1.1: BACK UP your existing database first.
-- Run ONCE after completing Phase 20.1. No table drops, deletes or migrations.
-- This extends the existing hospital_directory_facilities table in place.
-- If the ALTER was already run, do not rerun it. Check DESCRIBE first.
USE arogyamitra;

ALTER TABLE hospital_directory_facilities
    MODIFY COLUMN facility_type ENUM(
        'general_hospital','district_hospital','medical_college_hospital',
        'specialty_hospital','other',
        'community_health_centre','private_hospital','eye_hospital',
        'taluk_headquarters_hospital','taluk_hospital','dialysis_centre',
        'women_and_children_hospital','cardiac_centre','nursing_home',
        'maternity_hospital','orthopaedic_hospital','cancer_hospital',
        'ent_hospital','palliative_care_centre'
    ) NOT NULL,
    ADD COLUMN pincode CHAR(6) NULL,
    ADD COLUMN directory_phone_raw VARCHAR(60) NULL,
    ADD COLUMN alt_phone VARCHAR(25) NULL,
    ADD COLUMN alt_phone_raw VARCHAR(60) NULL,
    ADD COLUMN directory_email VARCHAR(180) NULL,
    ADD COLUMN source_latitude DECIMAL(11,8) NULL,
    ADD COLUMN source_longitude DECIMAL(11,8) NULL,
    ADD COLUMN coordinate_status ENUM('not_imported','source_provided_unverified',
        'missing_needs_geocoding','suspect_review_first') NOT NULL DEFAULT 'not_imported',
    ADD COLUMN verification_priority VARCHAR(30) NULL,
    ADD COLUMN geocode_query VARCHAR(500) NULL,
    ADD COLUMN phone_status VARCHAR(25) NULL,
    ADD COLUMN email_status VARCHAR(25) NULL,
    ADD COLUMN pincode_status VARCHAR(25) NULL,
    ADD COLUMN address_quality VARCHAR(25) NULL,
    ADD COLUMN dedupe_status ENUM('unique','possible_duplicate_review') NOT NULL DEFAULT 'unique',
    ADD COLUMN source_notes VARCHAR(1000) NULL,
    ADD INDEX ix_hd_v2_public (is_active,dedupe_status,district,ownership,facility_type);

-- Existing latitude / longitude, coordinate_source_url and coordinate_checked_on
-- are retained for separately reviewed coordinates ONLY. Do not copy the
-- source_latitude / source_longitude columns into them automatically.
-- Existing emergency_status, identity, IDs and activation flags are preserved.
DESCRIBE hospital_directory_facilities;
