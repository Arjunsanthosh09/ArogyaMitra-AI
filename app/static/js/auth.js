document.addEventListener("DOMContentLoaded", function () {

    // Password visibility

    const toggleButtons = document.querySelectorAll(
        ".password-toggle"
    );

    toggleButtons.forEach(function (button) {

        button.addEventListener("click", function () {

            const input = document.getElementById(
                button.dataset.target
            );

            if (!input) return;

            const showPassword = input.type === "password";

            input.type = showPassword
                ? "text"
                : "password";

            button.innerHTML = showPassword
                ? '<i data-lucide="eye-off"></i>'
                : '<i data-lucide="eye"></i>';

            button.setAttribute(
                "aria-label",
                showPassword
                    ? "Hide password"
                    : "Show password"
            );

            if (window.lucide) {

                window.lucide.createIcons();

            }

        });

    });


    // Password strength indicator

    const password = document.getElementById("password");

    const strengthBar = document.getElementById("strengthBar");

    const strengthText = document.getElementById("strengthText");

    if (password && strengthBar && strengthText) {

        password.addEventListener("input", function () {

            const value = password.value;

            let score = 0;

            if (value.length >= 12) score++;
            if (value.length >= 16) score++;
            if (/[a-z]/.test(value) &&
                /[A-Z]/.test(value)) score++;

            if (/[0-9]/.test(value)) score++;
            if (/[^A-Za-z0-9]/.test(value)) score++;

            const colors = [
                "#dc3545",
                "#dc3545",
                "#f59e0b",
                "#eab308",
                "#168779",
                "#168779"
            ];

            const labels = [
                "Very weak",
                "Weak",
                "Fair",
                "Moderate",
                "Strong",
                "Very strong"
            ];

            strengthBar.style.width = value
                ? `${Math.max(10, score * 20)}%`
                : "0%";

            strengthBar.style.background = colors[score];

            strengthText.textContent = value
                ? `${labels[score]} — estimated strength`
                : "Use at least 12 characters.";

            if (value.length > 0 && value.length < 12) {

                strengthText.textContent =
                    "Password is too short.";

            }

        });

    }


    // Confirm password validation

    const confirmPassword = document.getElementById(
        "confirm_password"
    );

    const passwordMatch = document.getElementById(
        "passwordMatch"
    );

    function checkPasswordMatch() {

        if (!password || !confirmPassword || !passwordMatch) {

            return;

        }

        if (!confirmPassword.value) {

            passwordMatch.textContent = "";

            confirmPassword.setCustomValidity("");

            return;

        }

        if (password.value === confirmPassword.value) {

            passwordMatch.textContent = "Passwords match.";

            passwordMatch.style.color = "#168779";

            confirmPassword.setCustomValidity("");

        } else {

            passwordMatch.textContent =
                "Passwords do not match.";

            passwordMatch.style.color = "#dc3545";

            confirmPassword.setCustomValidity(
                "Passwords do not match."
            );

        }

    }

    if (password && confirmPassword) {

        password.addEventListener(
            "input",
            checkPasswordMatch
        );

        confirmPassword.addEventListener(
            "input",
            checkPasswordMatch
        );

    }

});