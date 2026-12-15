document.addEventListener("DOMContentLoaded", function () {

    if (window.lucide) {

        window.lucide.createIcons();

    }

    // Responsive sidebar

    const sidebar = document.getElementById("sidebar");

    const sidebarToggle = document.getElementById(
        "sidebarToggle"
    );

    const overlay = document.getElementById(
        "sidebarOverlay"
    );

    function closeSidebar() {

        sidebar.classList.remove("open");

        overlay.classList.remove("active");

        sidebarToggle.setAttribute(
            "aria-expanded",
            "false"
        );

    }

    sidebarToggle.addEventListener("click", function () {

        const isOpen = sidebar.classList.toggle("open");

        overlay.classList.toggle("active", isOpen);

        sidebarToggle.setAttribute(
            "aria-expanded",
            String(isOpen)
        );

    });

    overlay.addEventListener("click", closeSidebar);

    document.addEventListener("keydown", function (event) {

        if (event.key === "Escape") {

            closeSidebar();

        }

    });

    // Planned healthcare feature dialog

    const dialog = document.getElementById(
        "featureDialog"
    );

    const dialogTitle = document.getElementById(
        "dialogTitle"
    );

    const closeDialog = document.getElementById(
        "closeDialog"
    );

    document.querySelectorAll(
        ".planned-link"
    ).forEach(function (button) {

        button.addEventListener("click", function () {

            dialogTitle.textContent =
                button.dataset.feature;

            closeSidebar();

            dialog.showModal();

        });

    });

    closeDialog.addEventListener("click", function () {

        dialog.close();

    });

    dialog.addEventListener("click", function (event) {

        if (event.target === dialog) {

            const bounds = dialog.getBoundingClientRect();

            if (
                event.clientX < bounds.left ||
                event.clientX > bounds.right ||
                event.clientY < bounds.top ||
                event.clientY > bounds.bottom
            ) {

                dialog.close();

            }

        }

    });

});