document.addEventListener("DOMContentLoaded", function () {

    // =====================================
    // Initialise Lucide Icons
    // =====================================

    function initialiseIcons() {

        if (window.lucide) {
            window.lucide.createIcons();
        }

    }

    initialiseIcons();


    // =====================================
    // Mobile Navigation
    // =====================================

    const menuToggle = document.getElementById("menuToggle");
    const navLinks = document.getElementById("navLinks");

    function closeMenu() {

        if (!menuToggle || !navLinks) {
            return;
        }

        navLinks.classList.remove("active");

        menuToggle.setAttribute("aria-expanded", "false");

        menuToggle.innerHTML = '<i data-lucide="menu"></i>';

        initialiseIcons();

    }

    if (menuToggle && navLinks) {

        menuToggle.addEventListener("click", function () {

            const isOpen = navLinks.classList.toggle("active");

            menuToggle.setAttribute(
                "aria-expanded",
                String(isOpen)
            );

            menuToggle.innerHTML = isOpen
                ? '<i data-lucide="x"></i>'
                : '<i data-lucide="menu"></i>';

            initialiseIcons();

        });

        navLinks.querySelectorAll("a").forEach(function (link) {

            link.addEventListener("click", closeMenu);

        });

        document.addEventListener("keydown", function (event) {

            if (event.key === "Escape") {
                closeMenu();
            }

        });

        document.addEventListener("click", function (event) {

            if (
                !navLinks.contains(event.target) &&
                !menuToggle.contains(event.target)
            ) {
                closeMenu();
            }

        });

    }


    // =====================================
    // Header and Back-to-top Button
    // =====================================

    const header = document.getElementById("header");

    const backToTop = document.getElementById("backToTop");

    function handleScroll() {

        if (header) {

            header.classList.toggle(
                "scrolled",
                window.scrollY > 30
            );

        }

        if (backToTop) {

            backToTop.classList.toggle(
                "visible",
                window.scrollY > 400
            );

        }

    }

    window.addEventListener(
        "scroll",
        handleScroll,
        { passive: true }
    );

    handleScroll();

    if (backToTop) {

        backToTop.addEventListener("click", function () {

            const reducedMotion = window.matchMedia(
                "(prefers-reduced-motion: reduce)"
            ).matches;

            window.scrollTo({
                top: 0,
                behavior: reducedMotion ? "auto" : "smooth"
            });

        });

    }


    // =====================================
    // Scroll Reveal Animations
    // =====================================

    const revealElements = document.querySelectorAll(".reveal");

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;

    if (
        "IntersectionObserver" in window &&
        !reducedMotion
    ) {

        document.body.classList.add("js-reveal");

        const observer = new IntersectionObserver(
            function (entries) {

                entries.forEach(function (entry) {

                    if (entry.isIntersecting) {

                        entry.target.classList.add("visible");

                        observer.unobserve(entry.target);

                    }

                });

            },
            {
                threshold: 0.1
            }
        );

        revealElements.forEach(function (element) {

            observer.observe(element);

        });

    }


    // =====================================
    // FAQ Accordion
    // =====================================

    const faqItems = document.querySelectorAll(".faq-item");

    faqItems.forEach(function (item) {

        item.addEventListener("toggle", function () {

            if (item.open) {

                faqItems.forEach(function (otherItem) {

                    if (otherItem !== item) {

                        otherItem.open = false;

                    }

                });

            }

        });

    });


    // =====================================
    // Dismiss Flash Messages
    // =====================================

    const flashButtons = document.querySelectorAll(".flash-close");

    flashButtons.forEach(function (button) {

        button.addEventListener("click", function () {

            const message = button.closest(".flash-message");

            if (message) {
                message.remove();
            }

        });

    });


    console.log("ArogyaMitra AI initialized successfully.");

});