document.addEventListener("DOMContentLoaded", function () {

    // Address character counter

    const address = document.getElementById(
        "address"
    );

    const addressCount = document.getElementById(
        "ecAddressCount"
    );

    function updateAddressCount() {

        if (address && addressCount) {

            addressCount.textContent =
                address.value.length + " / 500";

        }

    }

    if (address) {

        address.addEventListener(
            "input",
            updateAddressCount
        );

        updateAddressCount();

    }


    // Mobile number validation

    const phone = document.getElementById(
        "phone"
    );

    const alternatePhone = document.getElementById(
        "alternate_phone"
    );

    function normalizePhone(value) {

        return value
            .replace(/[\s-]/g, "")
            .replace(/^\+91/, "");

    }

    function validatePhones() {

        if (!phone) return;

        const primary = normalizePhone(
            phone.value
        );

        const validPhone = /^[6-9]\d{9}$/;

        if (primary && !validPhone.test(primary)) {

            phone.setCustomValidity(
                "Enter a valid 10-digit Indian mobile number."
            );

        } else {

            phone.setCustomValidity("");

        }

        if (alternatePhone) {

            const alternate = normalizePhone(
                alternatePhone.value
            );

            if (alternate && !validPhone.test(alternate)) {

                alternatePhone.setCustomValidity(
                    "Enter a valid alternative mobile number."
                );

            } else if (
                alternate && alternate === primary
            ) {

                alternatePhone.setCustomValidity(
                    "Alternative number must be different."
                );

            } else {

                alternatePhone.setCustomValidity("");

            }

        }

    }

    if (phone) {

        phone.addEventListener(
            "input",
            validatePhones
        );

    }

    if (alternatePhone) {

        alternatePhone.addEventListener(
            "input",
            validatePhones
        );

    }

    validatePhones();


    // Delete confirmation dialog

    const dialog = document.getElementById(
        "ecDeleteDialog"
    );

    const cancelDelete = document.getElementById(
        "ecCancelDelete"
    );

    const confirmDelete = document.getElementById(
        "ecConfirmDelete"
    );

    let selectedForm = null;

    document.querySelectorAll(
        ".ec-delete-form"
    ).forEach(function (form) {

        form.addEventListener("submit", function (event) {

            event.preventDefault();

            if (dialog && dialog.showModal) {

                selectedForm = form;

                dialog.showModal();

            } else if (
                window.confirm(
                    "Delete this emergency contact?"
                )
            ) {

                form.submit();

            }

        });

    });

    if (dialog && cancelDelete) {

        cancelDelete.addEventListener(
            "click",
            function () {

                selectedForm = null;

                dialog.close();

            }
        );

    }

    if (dialog && confirmDelete) {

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