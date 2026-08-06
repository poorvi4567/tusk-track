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


    // ── 2. Elephant Cursor & Footprints ──
    var cursor = document.getElementById("magnetic-cursor");
    
    // Inject Elephant SVG into cursor
    if (cursor) {
        cursor.innerHTML = '<svg id="elephant-icon" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M19.78,9.75C19.46,8.71 18.55,8 17.5,8H17V6.5C17,5.12 15.88,4 14.5,4C13.56,4 12.75,4.5 12.31,5.32C11.96,5.11 11.54,5 11.11,5H7.5C5.57,5 4,6.57 4,8.5V18.5C4,19.33 4.67,20 5.5,20C6.33,20 7,19.33 7,18.5V15H8V18.5C8,19.33 8.67,20 9.5,20C10.33,20 11,19.33 11,18.5V15H15V18.5C15,19.33 15.67,20 16.5,20C17.33,20 18,19.33 18,18.5V15.54C18.87,15.19 19.5,14.33 19.5,13.33V11C19.5,10.68 19.66,10.15 19.78,9.75ZM15,13.5C14.17,13.5 13.5,12.83 13.5,12C13.5,11.17 14.17,10.5 15,10.5C15.83,10.5 16.5,11.17 16.5,12C16.5,12.83 15.83,13.5 15,13.5Z" /></svg>';
        
        var elephantIcon = document.getElementById("elephant-icon");
        
        var mouseX = window.innerWidth / 2;
        var mouseY = window.innerHeight / 2;
        var lastMouseX = mouseX;
        
        var isLeftFoot = true;
        var throttleTimer = null;

        var footprintSVG = '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><circle cx="12" cy="14" r="6"/><circle cx="6" cy="6" r="3"/><circle cx="12" cy="4" r="3"/><circle cx="18" cy="6" r="3"/></svg>';

        function dropFootprint(x, y) {
            var footprint = document.createElement("div");
            footprint.className = "footprint-trail";
            footprint.innerHTML = footprintSVG;
            
            // Alternate left/right slightly for realistic gait
            var offsetX = isLeftFoot ? -8 : 8;
            var offsetY = isLeftFoot ? 4 : -4;
            isLeftFoot = !isLeftFoot;
            
            footprint.style.left = (x + offsetX) + "px";
            footprint.style.top = (y + offsetY) + "px";
            
            document.body.appendChild(footprint);
            
            if (typeof gsap !== 'undefined') {
                gsap.timeline({
                    onComplete: function() {
                        footprint.remove();
                    }
                })
                .fromTo(footprint, { scale: 0.8, opacity: 0 }, { scale: 1, opacity: 0.8, duration: 0.1, ease: "power1.out" }) 
                .to(footprint, { x: 1, y: 1, duration: 0.05, yoyo: true, repeat: 3 }) 
                .to(footprint, { opacity: 0.8, duration: 1.5 }) 
                .to(footprint, { opacity: 0, scale: 0, duration: 0.5, ease: "power2.inOut" }); 
            } else {
                setTimeout(function() {
                    footprint.remove();
                }, 2000);
            }
        }

        // Handle mouse movement
        window.addEventListener("mousemove", function(e) {
            mouseX = e.clientX;
            mouseY = e.clientY;
            
            cursor.style.transform = "translate(-50%, -50%) translate(" + mouseX + "px, " + mouseY + "px)";
            
            if (elephantIcon) {
                var deltaX = mouseX - lastMouseX;
                if (deltaX > 2) {
                    elephantIcon.style.transform = "scaleX(-1)"; // walking right
                } else if (deltaX < -2) {
                    elephantIcon.style.transform = "scaleX(1)"; // walking left
                }
            }
            lastMouseX = mouseX;

            if (!throttleTimer) {
                throttleTimer = setTimeout(function() {
                    dropFootprint(mouseX, mouseY);
                    throttleTimer = null;
                }, 180);
            }
        });

        window.addEventListener("scroll", function() {
            if (!throttleTimer) {
                throttleTimer = setTimeout(function() {
                    dropFootprint(mouseX, mouseY);
                    throttleTimer = null;
                }, 180);
            }
        }, { passive: true });
    }
});
