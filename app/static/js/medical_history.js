document.addEventListener("DOMContentLoaded", function () {

    // Character counter

    const description = document.getElementById(
        "description"
    );

    const counter = document.getElementById(
        "characterCount"
    );

    function updateCounter() {

        if (description && counter) {

            counter.textContent =
                description.value.length + " / 5000";

        }

    }

    if (description) {

        description.addEventListener(
            "input",
            updateCounter
        );

        updateCounter();

    }


    // Category-specific guidance

    const category = document.getElementById(
        "category"
    );

    const categoryHelp = document.getElementById(
        "categoryHelp"
    );

    const guidance = {

        condition:
            "Include condition name and known diagnosis details.",

        allergy:
            "Include the allergen and known reactions.",

        surgery:
            "Include procedure name and relevant history.",

        medication:
            "Record prescribed medicine, dosage and frequency.",

        illness:
            "Include previous illness and recovery information.",

        family_history:
            "Include relevant family conditions without unnecessary identifiers.",

        hospitalisation:
            "Include admission reason and relevant details.",

        other:
            "Enter relevant medical information."

    };

    function updateGuidance() {

        if (category && categoryHelp) {

            categoryHelp.textContent =
                guidance[category.value] ||
                "Enter relevant medical details.";

        }

    }

    if (category) {

        category.addEventListener(
            "change",
            updateGuidance
        );

        updateGuidance();

    }


    // Delete confirmation

    const dialog = document.getElementById(
        "deleteRecordDialog"
    );

    const cancelDelete = document.getElementById(
        "cancelDelete"
    );

    const confirmDelete = document.getElementById(
        "confirmDelete"
    );

    let selectedForm = null;

    document.querySelectorAll(
        ".mh-delete-form"
    ).forEach(function (form) {

        form.addEventListener("submit", function (event) {

            event.preventDefault();

            if (dialog && dialog.showModal) {

                selectedForm = form;

                dialog.showModal();

            } else if (
                window.confirm("Delete this medical record?")
            ) {

                form.submit();

            }

        });

    });

    if (cancelDelete && dialog) {

        cancelDelete.addEventListener(
            "click",
            function () {

                selectedForm = null;

                dialog.close();

            }
        );

    }

    if (confirmDelete && dialog) {

        confirmDelete.addEventListener(
            "click",
            function () {

                if (selectedForm) {

                    confirmDelete.disabled = true;

                    selectedForm.submit();

                }

            }
        );

        dialog.addEventListener("close", function () {

            selectedForm = null;

            confirmDelete.disabled = false;

        });

    }

});