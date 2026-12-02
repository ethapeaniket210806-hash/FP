/**
 * Flight Prediction Controller.
 * Handles form validation, asynchronous inference requests,
 * probability updates, and dynamic Plotly feature explainability charts.
 */

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        await runPrediction();
    });
});

async function runPrediction() {
    const btn = document.getElementById('btnSubmitPrediction');
    const resultCard = document.getElementById('predictionResultCard');

    const origin = document.getElementById('predOrigin')?.value || '';
    const dest = document.getElementById('predDestination')?.value || '';

    if (origin === dest) {
        if (typeof showToast === 'function') {
            showToast('Origin and Destination airports cannot be identical.', 'error');
        } else {
            alert('Origin and Destination airports cannot be identical.');
        }
        return;
    }

    const payload = {
        airline:                    document.getElementById('predAirline')?.value || 'DL',
        model_name:                 document.getElementById('predModel')?.value || 'Random Forest',
        origin_airport:             origin,
        destination_airport:        dest,
        month:                      parseInt(document.getElementById('predMonth')?.value || 7, 10),
        day:                        parseInt(document.getElementById('predDay')?.value || 15, 10),
        day_of_week:                parseInt(document.getElementById('predDayOfWeek')?.value || 5, 10),
        scheduled_departure_hour:   parseInt(document.getElementById('predHour')?.value || 18, 10),
        distance:                   parseFloat(document.getElementById('predDistance')?.value || 600),
        scheduled_time:             parseFloat(document.getElementById('predDuration')?.value || 120),
    };

    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner" style="width:16px;height:16px;border-width:2px;display:inline-block;vertical-align:middle;margin-right:8px;"></span> Computing ML Inference...';
    }

    try {
        const resp = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        const data = await resp.json();
        if (!resp.ok || !data.success) {
            throw new Error(data.error || 'Prediction calculation failed');
        }

        renderPredictionResult(data.prediction);
        if (resultCard) {
            resultCard.style.display = 'block';
            resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }

    } catch (err) {
        console.error('Inference error:', err);
        if (typeof showToast === 'function') {
            showToast(`Prediction failed: ${err.message}`, 'error');
        } else {
            alert(`Prediction failed: ${err.message}`);
        }
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg> Generate Flight Delay Prediction';
        }
    }
}

function renderPredictionResult(p) {
    if (!p) return;

    // 1. Result Title & Class
    const titleEl = document.getElementById('predOutcomeTitle');
    const badgeEl = document.getElementById('predOutcomeBadge');
    const riskPill = document.getElementById('predRiskPill');

    if (p.is_delayed) {
        if (titleEl) {
            titleEl.textContent = 'Delayed (>15 min)';
            titleEl.style.color = '#FF4444';
        }
        if (badgeEl) {
            badgeEl.className = 'badge badge-danger';
            badgeEl.textContent = 'HIGH DELAY RISK';
        }
    } else {
        if (titleEl) {
            titleEl.textContent = 'On-Time (≤15 min)';
            titleEl.style.color = '#00FF88';
        }
        if (badgeEl) {
            badgeEl.className = 'badge badge-success';
            badgeEl.textContent = 'ON-TIME PREDICTED';
        }
    }

    if (riskPill) {
        riskPill.className = p.is_delayed ? 'badge badge-danger' : 'badge badge-success';
        riskPill.textContent = p.risk_level || 'Moderate';
    }

    // 2. Probability Progress Bars
    const delayProb = p.delay_probability || 0;
    const ontimeProb = p.ontime_probability || 0;

    const valDelay = document.getElementById('predProbValDelay');
    const barDelay = document.getElementById('predProbBarDelay');
    if (valDelay) valDelay.textContent = `${delayProb.toFixed(1)}%`;
    if (barDelay) barDelay.style.width = `${Math.min(100, Math.max(0, delayProb))}%`;

    const valOntime = document.getElementById('predProbValOntime');
    const barOntime = document.getElementById('predProbBarOntime');
    if (valOntime) valOntime.textContent = `${ontimeProb.toFixed(1)}%`;
    if (barOntime) barOntime.style.width = `${Math.min(100, Math.max(0, ontimeProb))}%`;

    // 3. Model & Confidence
    const modelNameEl = document.getElementById('predModelName');
    const confEl = document.getElementById('predConfidence');
    if (modelNameEl) modelNameEl.textContent = p.model_used || 'Random Forest';
    if (confEl) confEl.textContent = `${p.confidence_percentage}%`;

    // 4. Feature Contributions / Explainability Chart
    renderFeatureExplainabilityChart(p.feature_contributions || []);

    // 5. Factors List
    const factorsList = document.getElementById('predFactorsList');
    if (factorsList && p.key_factors) {
        factorsList.innerHTML = p.key_factors.map(f => `
            <li style="display:flex; align-items:flex-start; gap:8px; color:#8EA695;">
                <span style="color:#00FF88;">▪</span>
                <span>${f}</span>
            </li>
        `).join('');
    }

    // 6. Disclaimer
    const discEl = document.getElementById('predDisclaimer');
    if (discEl && p.disclaimer) {
        discEl.textContent = p.disclaimer;
    }
}

function renderFeatureExplainabilityChart(contributions) {
    const container = document.getElementById('chart_feature_explainability');
    if (!container || !contributions || contributions.length === 0) return;

    // Reverse for ascending horizontal display
    const items = [...contributions].reverse();
    const names = items.map(c => c.feature);
    const weights = items.map(c => c.weight_percentage);

    const trace = {
        x: weights,
        y: names,
        type: 'bar',
        orientation: 'h',
        marker: {
            color: '#123524',
            line: { color: '#00FF88', width: 1.5 },
        },
        hovertemplate: '<b>%{y}</b><br>Influence: %{x:.1f}%<extra></extra>',
    };

    const layout = {
        ...window.PLOTLY_DARK_LAYOUT,
        margin: { t: 10, r: 20, b: 30, l: 155 },
        xaxis: {
            ...window.PLOTLY_DARK_LAYOUT.xaxis,
            title: 'Relative Influence (%)',
            ticksuffix: '%',
        },
        yaxis: {
            ...window.PLOTLY_DARK_LAYOUT.yaxis,
            automargin: true,
        },
    };

    Plotly.react('chart_feature_explainability', [trace], layout, window.PLOTLY_CONFIG);
}
