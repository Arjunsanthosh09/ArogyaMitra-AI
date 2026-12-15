document.addEventListener("DOMContentLoaded", function () {

    const dobInput = document.getElementById(
        "date_of_birth"
    );

    const ageInput = document.getElementById("age");

    const profileForm = document.getElementById(
        "profileForm"
    );

    // Automatic age calculation

    function calculateAge() {

        if (!dobInput || !ageInput) {

            return;

        }

        if (!dobInput.value) {

            ageInput.value = "";

            return;

        }

        const parts = dobInput.value.split("-").map(Number);

        const year = parts[0];
        const month = parts[1];
        const day = parts[2];

        const today = new Date();

        let age = today.getFullYear() - year;

        const currentMonth = today.getMonth() + 1;

        const currentDay = today.getDate();

        if (
            currentMonth < month ||
            (
                currentMonth === month &&
                currentDay < day
            )
        ) {

            age--;

        }

        if (
            !Number.isFinite(age) ||
            age < 0 ||
            age > 120
        ) {

            ageInput.value = "";

            dobInput.setCustomValidity(
                "Please enter a valid date of birth."
            );

        } else {

            dobInput.setCustomValidity("");

            ageInput.value = age + " years";

        }

    }

    if (dobInput && ageInput) {

        dobInput.addEventListener(
            "input",
            calculateAge
        );

        dobInput.addEventListener(
            "change",
            calculateAge
        );

        dobInput.addEventListener("input", function () {

            if (!dobInput.value) {

                dobInput.setCustomValidity("");

            }

        });

        calculateAge();

    }


    // Prevent accidental repeated submissions

    if (profileForm) {

        profileForm.addEventListener("submit", function () {

            const submitButton = profileForm.querySelector(
                'button[type="submit"]'
            );

            if (submitButton) {

                submitButton.disabled = true;

                submitButton.textContent = "Saving...";

            }

        });

        window.addEventListener("pageshow", function () {

            const submitButton = profileForm.querySelector(
                'button[type="submit"]'
            );

            if (submitButton && submitButton.disabled) {

                submitButton.disabled = false;

                submitButton.textContent = "Save Changes";

            }

        });

    }

});