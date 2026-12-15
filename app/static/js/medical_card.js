document.addEventListener("DOMContentLoaded", function () {

    // Print medical card

    const printButton = document.getElementById(
        "printMedicalCard"
    );

    if (printButton) {

        printButton.addEventListener(
            "click",
            function () {

                window.print();

            }
        );

    }


    // Emergency notes character counter

    const notes = document.getElementById(
        "emergency_notes"
    );

    const notesCount = document.getElementById(
        "mcNotesCount"
    );

    function updateNotesCount() {

        if (!notes || !notesCount) return;

        const length = notes.value.length;

        notesCount.textContent =
            length + " / 2000";

        notesCount.style.color =
            length >= 2000
                ? "#dc3545"
                : "#64748b";

    }

    if (notes) {

        notes.addEventListener(
            "input",
            updateNotesCount
        );

        updateNotesCount();

    }


    // Prevent duplicate form submissions

    const form = document.getElementById(
        "medicalCardForm"
    );

    if (form) {

        const submitButton = form.querySelector(
            'button[type="submit"]'
        );

        form.addEventListener(
            "submit",
            function () {

                if (submitButton) {

                    submitButton.disabled = true;

                    submitButton.textContent =
                        "Saving Notes...";

                }

            }
        );

        window.addEventListener(
            "pageshow",
            function () {

                if (submitButton) {

                    submitButton.disabled = false;

                    submitButton.textContent =
                        "Save Emergency Notes";

                }

            }
        );

    }

});