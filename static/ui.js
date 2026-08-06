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


    // ── 2. Magnetic Target Cursor ──
    var dot = document.querySelector(".cursor-dot");
    var ring = document.querySelector(".cursor-ring");

    if (!dot || !ring) return;

    // Mouse position (raw)
    var mouseX = window.innerWidth / 2;
    var mouseY = window.innerHeight / 2;

    // Smoothed positions (dot follows fast, ring follows slower)
    var dotX = mouseX, dotY = mouseY;
    var ringX = mouseX, ringY = mouseY;

    // Magnetic snap target (when near an interactive element)
    var snapX = null, snapY = null;
    var isSnapping = false;
    var currentHoverClass = null;

    // Snap radius: how close the mouse must be to an element's center to trigger snap
    var SNAP_RADIUS = 60;

    // Collect all magnetic targets
    var interactiveSelector = "a, button, .tab-btn, select, input, .nav-link, .stat-card";
    var imageSelector = "img, .gallery-item, .leaflet-container";

    function getCenter(el) {
        var rect = el.getBoundingClientRect();
        return {
            x: rect.left + rect.width / 2,
            y: rect.top + rect.height / 2,
            w: rect.width,
            h: rect.height
        };
    }

    function distance(x1, y1, x2, y2) {
        return Math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
    }

    // Find the nearest magnetic target to the mouse
    function findNearestTarget() {
        var allInteractive = document.querySelectorAll(interactiveSelector);
        var allImages = document.querySelectorAll(imageSelector);
        var nearest = null;
        var nearestDist = Infinity;
        var nearestType = null;

        allInteractive.forEach(function(el) {
            var c = getCenter(el);
            // Use a wider snap zone for larger elements
            var effectiveRadius = SNAP_RADIUS + Math.min(c.w, c.h) * 0.15;
            var d = distance(mouseX, mouseY, c.x, c.y);
            if (d < effectiveRadius && d < nearestDist) {
                nearest = c;
                nearestDist = d;
                nearestType = "interactive";
            }
        });

        allImages.forEach(function(el) {
            var c = getCenter(el);
            var effectiveRadius = SNAP_RADIUS + Math.min(c.w, c.h) * 0.1;
            var d = distance(mouseX, mouseY, c.x, c.y);
            if (d < effectiveRadius && d < nearestDist) {
                nearest = c;
                nearestDist = d;
                nearestType = "image";
            }
        });

        return { target: nearest, dist: nearestDist, type: nearestType };
    }

    // Animation loop
    function animate() {
        var result = findNearestTarget();

        if (result.target) {
            isSnapping = true;
            // Soft snap: blend mouse position toward element center
            var strength = 1 - (result.dist / (SNAP_RADIUS + 40));
            strength = Math.max(0, Math.min(strength, 0.45)); // cap snap pull at 45%
            snapX = mouseX + (result.target.x - mouseX) * strength;
            snapY = mouseY + (result.target.y - mouseY) * strength;

            var hoverClass = result.type === "image" ? "cursor-hover-img" : "cursor-hover";
            if (currentHoverClass !== hoverClass) {
                ring.classList.remove("cursor-hover", "cursor-hover-img");
                dot.classList.remove("cursor-hover", "cursor-hover-img");
                ring.classList.add(hoverClass);
                dot.classList.add(hoverClass);
                currentHoverClass = hoverClass;
            }
        } else {
            isSnapping = false;
            snapX = null;
            snapY = null;
            if (currentHoverClass) {
                ring.classList.remove("cursor-hover", "cursor-hover-img");
                dot.classList.remove("cursor-hover", "cursor-hover-img");
                currentHoverClass = null;
            }
        }

        // Target position (either snapped or raw mouse)
        var targetX = snapX !== null ? snapX : mouseX;
        var targetY = snapY !== null ? snapY : mouseY;

        // Dot follows quickly (lerp 0.2)
        dotX += (targetX - dotX) * 0.2;
        dotY += (targetY - dotY) * 0.2;

        // Ring follows more lazily (lerp 0.1) for a trailing feel
        ringX += (targetX - ringX) * 0.1;
        ringY += (targetY - ringY) * 0.1;

        dot.style.transform = "translate(-50%, -50%) translate(" + dotX + "px, " + dotY + "px)";
        ring.style.transform = "translate(-50%, -50%) translate(" + ringX + "px, " + ringY + "px)";

        requestAnimationFrame(animate);
    }
    animate();

    // Track raw mouse position
    window.addEventListener("mousemove", function(e) {
        mouseX = e.clientX;
        mouseY = e.clientY;
    });

    // Hide cursor when mouse leaves the window
    document.addEventListener("mouseleave", function() {
        dot.style.opacity = "0";
        ring.style.opacity = "0";
    });
    document.addEventListener("mouseenter", function() {
        dot.style.opacity = "1";
        ring.style.opacity = "0.6";
    });
});
