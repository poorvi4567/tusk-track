document.addEventListener("DOMContentLoaded", function() {
    // ── 1. GSAP ScrollTrigger for Hero Animation ──
    if (typeof gsap !== 'undefined' && typeof ScrollTrigger !== 'undefined') {
        gsap.registerPlugin(ScrollTrigger);

        var tl = gsap.timeline({
            scrollTrigger: {
                trigger: ".main-content",
                start: "top bottom", 
                end: "top 20%",      
                scrub: 1             
            }
        });

        tl.to("#hero-title", {
            scale: 4,
            opacity: 0,
            ease: "power2.inOut"
        }, 0);

        tl.to(".corner-leaf", {
            scale: 1.5,
            opacity: 0,
            ease: "power1.inOut"
        }, 0);
    } else {
        console.warn("GSAP or ScrollTrigger is not loaded.");
    }


    // ── 2. Magnetic Cursor ──
    var cursor = document.getElementById("magnetic-cursor");
    
    if (cursor) {
        var mouseX = window.innerWidth / 2;
        var mouseY = window.innerHeight / 2;
        var cursorX = mouseX;
        var cursorY = mouseY;

        // Smooth follow using requestAnimationFrame
        function animateCursor() {
            cursorX += (mouseX - cursorX) * 0.15;
            cursorY += (mouseY - cursorY) * 0.15;
            cursor.style.transform = "translate(-50%, -50%) translate(" + cursorX + "px, " + cursorY + "px)";
            requestAnimationFrame(animateCursor);
        }
        animateCursor();

        window.addEventListener("mousemove", function(e) {
            mouseX = e.clientX;
            mouseY = e.clientY;
        });

        // Expand cursor on hover over interactive elements
        var hoverTargets = document.querySelectorAll("a, button, .card, .tab-btn, select, input, .gallery-item, .nav-link, .stat-card");
        hoverTargets.forEach(function(el) {
            el.addEventListener("mouseenter", function() {
                cursor.classList.add("cursor-hover");
            });
            el.addEventListener("mouseleave", function() {
                cursor.classList.remove("cursor-hover");
            });
        });
    }

});
