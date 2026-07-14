document.addEventListener("DOMContentLoaded", () => {
    // ── Elements ──
    const navButtons = document.querySelectorAll(".nav-btn");
    const tabPanes = document.querySelectorAll(".tab-pane");
    const tabTitle = document.getElementById("tab-title");
    const tabSubtitle = document.getElementById("tab-subtitle");

    // Dropdowns
    const estateSelect = document.getElementById("estate-select");
    const monthSelect = document.getElementById("month-select");
    const timeSelect = document.getElementById("time-select");
    const herdSelect = document.getElementById("herd-select");

    const mapMonthSelect = document.getElementById("map-month-select");
    const mapTimeSelect = document.getElementById("map-time-select");

    // KPI Headers
    const kpiSightings = document.getElementById("kpi-sightings");
    const kpiConflicts = document.getElementById("kpi-conflicts");
    const kpiRate = document.getElementById("kpi-rate");

    // Form & Button Loader
    const predictForm = document.getElementById("predict-form");
    const btnLoader = document.getElementById("btn-loader");
    const runPredictionBtn = document.getElementById("run-prediction-btn");

    // Prediction Displays
    const gaugeFill = document.getElementById("gauge-fill");
    const gaugeProb = document.getElementById("gauge-prob");
    const riskBadge = document.getElementById("risk-badge");
    const histNote = document.getElementById("hist-note");
    const actionList = document.getElementById("action-list");
    const actionsCard = document.getElementById("actions-card");
    const movementTbody = document.getElementById("movement-tbody");

    // Dynamic Map Displays
    const updateMapBtn = document.getElementById("update-map-btn");

    // Leaflet map instances and layer groups
    let map = null;
    let backgroundPoints = [];
    let backgroundLayerGroup = null;
    let activePointsLayerGroup = null;

    // Gauge circumference constant
    const GAUGE_CIRCUMFERENCE = 251.2;

    // ── 1. Tab Navigation ──
    navButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");

            // Deactivate all buttons
            navButtons.forEach(b => b.classList.remove("active"));
            // Activate clicked button
            btn.classList.add("active");

            // Hide all tab panes
            tabPanes.forEach(pane => pane.classList.remove("active"));
            // Show targeted pane
            document.getElementById(targetTab).classList.add("active");

            // Update Header Titles
            updateHeaderTitles(targetTab);

            // Auto-load dynamic map on entering map tab
            if (targetTab === "hotspots-tab") {
                if (map) {
                    setTimeout(() => {
                        map.invalidateSize();
                    }, 50);
                }
                updateDynamicMap();
            }
        });
    });

    function updateHeaderTitles(tabId) {
        if (tabId === "predictor-tab") {
            tabTitle.textContent = "Operational Console";
            tabSubtitle.textContent = "Real-time risk assessment and migration predictions for forest rangers";
        } else if (tabId === "hotspots-tab") {
            tabTitle.textContent = "Dynamic Hotspot Map";
            tabSubtitle.textContent = "Diurnal and seasonal density plots generated directly from elephant coordinate overlays";
        } else if (tabId === "gallery-tab") {
            tabTitle.textContent = "Historical Analytics";
            tabSubtitle.textContent = "Exploratory charts mapping HEC incidents, seasonal movement, and named herds";
        } else if (tabId === "models-tab") {
            tabTitle.textContent = "Model Diagnostics";
            tabSubtitle.textContent = "Diagnostics explaining feature importances, curves, and predictive accuracy";
        }
    }

    // ── 2. Initialize Options & Stats ──
    async function initApp() {
        try {
            const res = await fetch("/api/init");
            const data = await res.json();

            // Populate KPIs
            kpiSightings.textContent = Number(data.stats.total_sightings).toLocaleString();
            kpiConflicts.textContent = Number(data.stats.total_conflicts).toLocaleString();
            kpiRate.textContent = data.stats.overall_rate;

            // Save background historical points
            backgroundPoints = data.background_points || [];

            // Populate Estates Dropdown
            estateSelect.innerHTML = "";
            data.estates.forEach(estate => {
                const opt = document.createElement("option");
                opt.value = estate;
                opt.textContent = estate;
                estateSelect.appendChild(opt);
            });

            // Populate Months Dropdowns
            monthSelect.innerHTML = "";
            mapMonthSelect.innerHTML = "";
            data.months.forEach(month => {
                const opt1 = document.createElement("option");
                opt1.value = month;
                opt1.textContent = month;
                if (month === "November") opt1.selected = true;
                monthSelect.appendChild(opt1);

                const opt2 = document.createElement("option");
                opt2.value = month;
                opt2.textContent = month;
                if (month === "November") opt2.selected = true;
                mapMonthSelect.appendChild(opt2);
            });

            // Populate Herds Dropdown
            herdSelect.innerHTML = "";
            data.herds.forEach(herd => {
                const opt = document.createElement("option");
                opt.value = herd;
                if (herd === "All") {
                    opt.textContent = "All Herds (Generic Overview)";
                } else if (herd === "Unknown") {
                    opt.textContent = "Unknown / Untagged";
                } else {
                    opt.textContent = herd;
                }
                herdSelect.appendChild(opt);
            });

        } catch (err) {
            console.error("Failed to load initialization variables:", err);
        }
    }

    // ── 3. Handle Prediction Submission ──
    predictForm.addEventListener("submit", async (e) => {
        e.preventDefault();

        // Show Loader
        btnLoader.classList.remove("hidden");
        runPredictionBtn.disabled = true;

        const estate = estateSelect.value;
        const month = monthSelect.value;
        const day_night = timeSelect.value;
        const herd = herdSelect.value;

        try {
            const queryParams = new URLSearchParams({ estate, month, day_night, herd });
            const res = await fetch(`/api/predict?${queryParams.toString()}`);
            const data = await res.json();

            updatePredictionUI(data);

        } catch (err) {
            console.error("Prediction failed:", err);
            alert("Error retrieving model prediction from server.");
        } finally {
            // Hide Loader
            btnLoader.classList.add("hidden");
            runPredictionBtn.disabled = false;
        }
    });

    function updatePredictionUI(data) {
        // ── A. Risk Probability and Gauge ──
        const probStr = data.conflict.conflict_prob; // e.g. "99.3%"
        const probVal = parseFloat(probStr) / 100;    // e.g. 0.993
        gaugeProb.textContent = probStr;

        // Animate Gauge Stroke:
        // offset 0 = full (100%), offset GAUGE_CIRCUMFERENCE = empty (0%)
        const offset = GAUGE_CIRCUMFERENCE - (probVal * GAUGE_CIRCUMFERENCE);
        gaugeFill.style.strokeDashoffset = offset;

        // Set Gauge Color based on risk level
        const riskLevel = data.conflict.risk_level; // HIGH, MEDIUM, LOW, VERY LOW
        riskBadge.textContent = riskLevel;

        // Remove old risk classes
        riskBadge.className = "risk-badge";
        actionsCard.className = "ranger-actions-card";

        let color = "var(--success)";
        let actionItems = [];

        if (riskLevel === "HIGH") {
            color = "var(--danger)";
            riskBadge.classList.add("danger");
            riskBadge.style.color = "var(--danger)";
            riskBadge.style.borderColor = "var(--danger)";
            riskBadge.style.backgroundColor = "var(--danger-bg)";
            actionsCard.classList.add("high-risk");

            actionItems = [
                ` <strong>CRITICAL RISK:</strong> High-risk herd (${data.conflict.elephant_id}) detected at ${data.conflict.estate} during ${data.conflict.day_night}time.`,
                " Dispatch Ranger Team Alpha and Beta immediately for containment patrol.",
                " Send localized Warning SMS broadcast to estate workers and plantation supervisors.",
                " Activate warning hazard strobe lights along major forest borders.",
                " Instruct local residents to remain indoors and secure livestock/grain storage houses."
            ];
        } else if (riskLevel === "MEDIUM") {
            color = "var(--warning)";
            riskBadge.classList.add("warning");
            riskBadge.style.color = "var(--warning)";
            riskBadge.style.borderColor = "var(--warning)";
            riskBadge.style.backgroundColor = "var(--warning-bg)";
            actionsCard.classList.add("medium-risk");

            actionItems = [
                `<strong>ALERT:</strong> Elevated conflict risk at ${data.conflict.estate} for ${data.conflict.month}.`,
                "Schedule routine vehicle patrols through plantation pathways.",
                "Deploy sound warning whistles/canisters if sighting coordinates move close to schools or residential quarters.",
                "Keep hotlines active with plantation supervisors to log further sightings."
            ];
        } else {
            color = "var(--success)";
            riskBadge.classList.add("success");
            riskBadge.style.color = "var(--success)";
            riskBadge.style.borderColor = "var(--success)";
            riskBadge.style.backgroundColor = "var(--success-bg)";

            actionItems = [
                ` <strong>NORMAL:</strong> Conflict probability is low (${data.conflict.conflict_prob}).`,
                " Perform routine foot patrols across the sector.",
                " Log sighting parameters and coordinates into the database for future model updates.",
                " Keep normal operations open in the sector."
            ];
        }

        // Apply gauge color
        gaugeFill.style.stroke = color;

        // Set historical note
        histNote.textContent = `Estate historical rate: ${data.conflict.estate_historical_conflict_rate}`;

        // Populate Actions List
        actionList.innerHTML = "";
        actionItems.forEach(item => {
            const li = document.createElement("li");
            li.className = "action-item";
            li.innerHTML = item;
            actionList.appendChild(li);
        });

        // ── B. Next Step Movement predictions table ──
        movementTbody.innerHTML = "";
        if (data.movement.length === 0) {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td colspan="6" class="empty-table">No transitions recorded for this herd. Model predicts elephant stays.</td>`;
            movementTbody.appendChild(tr);
        } else {
            data.movement.forEach(row => {
                const tr = document.createElement("tr");

                const agreeClass = row.Agreement === "✓ Both agree" ? "agree" : "ml-only";

                tr.innerHTML = `
                    <td><strong>${row["ML Rank"]}</strong></td>
                    <td><span class="zone-name">${row["Next Zone"]}</span></td>
                    <td class="prob-cell">${row["ML Prob"]}</td>
                    <td>${row["MC Rank"]}</td>
                    <td class="prob-cell">${row["MC Prob"]}</td>
                    <td><span class="table-badge ${agreeClass}">${row.Agreement}</span></td>
                `;
                movementTbody.appendChild(tr);
            });
        }
    }

    // ── 4. Handle Map Rendering ──
    function initMap(center) {
        if (map) return;

        map = L.map("leaflet-map", {
            center: [center.lat, center.lng],
            zoom: 12,
            renderer: L.canvas() // Canvas renderer yields superior performance for large datasets
        });

        // Add CartoDB Dark Matter tile layer
        L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
            subdomains: 'abcd',
            maxZoom: 20
        }).addTo(map);

        backgroundLayerGroup = L.layerGroup().addTo(map);
        activePointsLayerGroup = L.layerGroup().addTo(map);

        // Draw background layout immediately
        drawBackgroundPoints();
    }

    function drawBackgroundPoints() {
        if (!map || !backgroundLayerGroup || !backgroundPoints || backgroundPoints.length === 0) return;
        backgroundLayerGroup.clearLayers();
        backgroundPoints.forEach(pt => {
            L.circleMarker([pt.lat, pt.lng], {
                radius: 2,
                fillColor: '#4b5563',
                color: '#4b5563',
                weight: 0,
                opacity: 0,
                fillOpacity: 0.12,
                interactive: false
            }).addTo(backgroundLayerGroup);
        });
    }

    function drawActivePoints(points) {
        if (!map || !activePointsLayerGroup) return;
        activePointsLayerGroup.clearLayers();

        if (points.length === 0) return;

        const regionCounts = {};
        const markers = [];

        points.forEach((point, index) => {
            const reg = point.region;
            if (!regionCounts[reg]) {
                regionCounts[reg] = 0;
            }
            const count = regionCounts[reg]++;

            let lat = point.lat;
            let lng = point.lng;

            // Deterministic spiral jitter algorithm to distribute overlapping centroids beautifully
            if (count > 0) {
                const angle = count * 0.95;
                const r = 0.0006 * Math.sqrt(count);
                lat += r * Math.sin(angle);
                lng += r * Math.cos(angle);
            }

            const isConflict = point.is_conflict;
            const marker = L.circleMarker([lat, lng], {
                radius: isConflict ? 7 : 5.5,
                fillColor: isConflict ? '#f43f5e' : '#10b981',
                color: isConflict ? '#fda4af' : '#6ee7b7',
                weight: 1.5,
                opacity: 0.95,
                fillOpacity: 0.85
            });

            marker.bindPopup(`
                <div class="map-popup">
                    <h3>${point.region}</h3>
                    <p><strong>Status:</strong> ${isConflict ? '🔴 Conflict Event' : '🟢 Sighting / Stay'}</p>
                    <p><strong>Herd:</strong> ${point.elephant_id && point.elephant_id !== 'Unknown' ? point.elephant_id : 'Untagged Herd'}</p>
                    <p><strong>Location:</strong> ${point.lat.toFixed(4)}° N, ${point.lng.toFixed(4)}° E</p>
                </div>
            `);

            marker.addTo(activePointsLayerGroup);
            markers.push(marker);
        });

        // Fit map bounds to encompass all plotted points
        const group = new L.featureGroup(markers);
        map.fitBounds(group.getBounds(), {
            padding: [40, 40],
            maxZoom: 14 // Clamp zoom to prevent excessive auto-zooming on sparse filters
        });
    }

    updateMapBtn.addEventListener("click", updateDynamicMap);

    async function updateDynamicMap() {
        // Disable button while running
        updateMapBtn.disabled = true;
        updateMapBtn.textContent = "Plotting...";

        const month = mapMonthSelect.value;
        const day_night = mapTimeSelect.value;

        try {
            const queryParams = new URLSearchParams({ month, day_night });
            const res = await fetch(`/api/dynamic_map?${queryParams.toString()}`);
            const data = await res.json();

            // Determine centroid of active points for initialization center
            let center = { lat: 10.32, lng: 76.95 };
            if (data.points && data.points.length > 0) {
                let sumLat = 0, sumLng = 0;
                data.points.forEach(pt => {
                    sumLat += pt.lat;
                    sumLng += pt.lng;
                });
                center = {
                    lat: sumLat / data.points.length,
                    lng: sumLng / data.points.length
                };
            }

            // Lazy initialize Map element
            if (!map) {
                initMap(center);
            }

            // Draw current active points
            drawActivePoints(data.points || []);

            // Invalidate size to ensure map layout refreshes correctly in container
            setTimeout(() => {
                map.invalidateSize();
            }, 50);

        } catch (err) {
            console.error("Map fetch failed:", err);
            alert("Error loading spatial coordinate data.");
        } finally {
            updateMapBtn.disabled = false;
            updateMapBtn.textContent = "Update Hotspot Plot";
        }
    }

    // Initialize application settings
    initApp();
});
