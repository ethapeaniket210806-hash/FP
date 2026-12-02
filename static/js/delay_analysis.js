/**
 * Historical Delay Reasons Analysis Controller.
 * Manages 7 interactive Plotly charts, KPIs, and summary table updates.
 */

const CAUSE_COLORS = {
    'Airline (Carrier) Delay':  '#00FF88',
    'Weather Delay':            '#00D2D3',
    'Air System / NAS Delay':   '#39FF14',
    'Late Aircraft Delay':      '#FFA502',
    'Security Delay':           '#FF4444',
};

const ALL_CAUSES = [
    'Airline (Carrier) Delay',
    'Weather Delay',
    'Air System / NAS Delay',
    'Late Aircraft Delay',
    'Security Delay',
];

let drCurrentFilters = {
    airline: 'ALL',
    month: 'ALL',
    origin_airport: 'ALL',
    destination_airport: 'ALL',
};

document.addEventListener('DOMContentLoaded', () => {
    const applyBtn = document.getElementById('btnDrApply');
    const resetBtn = document.getElementById('btnDrReset');

    if (applyBtn) {
        applyBtn.addEventListener('click', () => {
            drCurrentFilters = gatherDrFilters();
            fetchAndRenderDelayAnalysis();
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            ['drFilterAirline', 'drFilterMonth', 'drFilterOrigin', 'drFilterDest'].forEach(id => {
                const el = document.getElementById(id);
                if (el) el.value = 'ALL';
            });
            drCurrentFilters = {
                airline: 'ALL',
                month: 'ALL',
                origin_airport: 'ALL',
                destination_airport: 'ALL',
            };
            fetchAndRenderDelayAnalysis();
        });
    }

    fetchAndRenderDelayAnalysis();
});

function gatherDrFilters() {
    return {
        airline:            document.getElementById('drFilterAirline')?.value || 'ALL',
        month:              document.getElementById('drFilterMonth')?.value   || 'ALL',
        origin_airport:     document.getElementById('drFilterOrigin')?.value  || 'ALL',
        destination_airport:document.getElementById('drFilterDest')?.value    || 'ALL',
    };
}

function setDrOverlays(active) {
    document.querySelectorAll('[id^="drLoadOverlay"]').forEach(el => {
        active ? el.classList.add('active') : el.classList.remove('active');
    });
}

async function fetchAndRenderDelayAnalysis() {
    setDrOverlays(true);
    try {
        const resp = await fetch('/api/delay-reasons/stats', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(drCurrentFilters),
        });

        if (!resp.ok) throw new Error(`HTTP Error ${resp.status}`);
        const data = await resp.json();
        if (!data.success) throw new Error(data.error || 'Delay analysis failed');

        if (!data.data_available) return;

        if (data.is_empty) {
            showDrEmptyBanner(data.message);
            updateDrKPIs(null);
            clearDrCharts();
            renderDrTable([]);
            return;
        }

        hideDrEmptyBanner();
        updateDrKPIs(data);
        renderDrCharts(data);
        renderDrTable(data.summary_table || []);

        const countBadge = document.getElementById('drCountBadge');
        if (countBadge) {
            countBadge.textContent = `${(data.total_rows || 0).toLocaleString()} Matching Flights`;
        }

    } catch (err) {
        console.error('Delay reasons error:', err);
        if (typeof showToast === 'function') showToast(`Error: ${err.message}`, 'error');
    } finally {
        setDrOverlays(false);
    }
}

// -----------------------------------------------------------------------------
// KPIs Update
// -----------------------------------------------------------------------------

function updateDrKPIs(data) {
    const setText = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };

    if (!data) {
        ['drKpiFlights', 'drKpiTotalMins', 'drKpiTopCause', 'drKpiTopCausePct', 'drKpiWeather', 'drKpiAirline'].forEach(id => setText(id, '—'));
        return;
    }

    setText('drKpiFlights', (data.total_rows || 0).toLocaleString());
    setText('drKpiTotalMins', `${(data.total_delay_minutes || 0).toLocaleString()} min`);

    const hrsEl = document.getElementById('drKpiTotalHours');
    if (hrsEl) hrsEl.textContent = `${(data.total_delay_hours || 0).toLocaleString()} total delay hours`;

    setText('drKpiTopCause', data.dominant_cause || '—');
    setText('drKpiTopCausePct', `${data.dominant_cause_pct || 0}% of all recorded delay`);

    const weatherIdx = data.cause_labels ? data.cause_labels.indexOf('Weather Delay') : -1;
    const airlineIdx = data.cause_labels ? data.cause_labels.indexOf('Airline (Carrier) Delay') : -1;

    setText('drKpiWeather', weatherIdx >= 0 ? (data.cause_flight_counts[weatherIdx] || 0).toLocaleString() : '—');
    setText('drKpiAirline', airlineIdx >= 0 ? (data.cause_flight_counts[airlineIdx] || 0).toLocaleString() : '—');
}

// -----------------------------------------------------------------------------
// 7 Dynamic Plotly Visualizations
// -----------------------------------------------------------------------------

function renderDrCharts(data) {
    if (!data) return;

    // Chart 1: Total delay minutes by reason
    if (document.getElementById('chart_dr_totals') && data.cause_labels) {
        const trace = {
            x: data.cause_labels,
            y: data.cause_totals,
            type: 'bar',
            marker: {
                color: data.cause_labels.map(l => CAUSE_COLORS[l] || '#00FF88'),
                line: { color: 'rgba(5,8,7,0.8)', width: 1 },
            },
            hovertemplate: '<b>%{x}</b><br>Total: %{y:,.0f} min<extra></extra>',
        };
        Plotly.react('chart_dr_totals', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Total Delay Minutes' },
        }, window.PLOTLY_CONFIG);
    }

    // Chart 2: Number of flights affected by each reason
    if (document.getElementById('chart_dr_flight_counts') && data.cause_labels) {
        const trace = {
            x: data.cause_labels,
            y: data.cause_flight_counts,
            type: 'bar',
            marker: {
                color: '#123524',
                line: { color: data.cause_labels.map(l => CAUSE_COLORS[l] || '#00FF88'), width: 2 },
            },
            hovertemplate: '<b>%{x}</b><br>Affected Flights: %{y:,}<extra></extra>',
        };
        Plotly.react('chart_dr_flight_counts', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Affected Flight Count' },
        }, window.PLOTLY_CONFIG);
    }

    // Chart 3: Percentage contribution of each reason (Donut)
    if (document.getElementById('chart_dr_pie') && data.cause_labels) {
        const trace = {
            labels: data.cause_labels,
            values: data.cause_percentages,
            type: 'pie',
            hole: 0.55,
            marker: {
                colors: data.cause_labels.map(l => CAUSE_COLORS[l] || '#00FF88'),
                line: { color: '#050807', width: 3 },
            },
            textinfo: 'label+percent',
            textposition: 'outside',
            textfont: { color: '#F4FFF5', family: 'Outfit, sans-serif', size: 11 },
            hovertemplate: '<b>%{label}</b><br>%{value:.1f}% of total delay<extra></extra>',
        };
        Plotly.react('chart_dr_pie', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            showlegend: false,
            margin: { t: 20, r: 20, b: 20, l: 20 },
        }, window.PLOTLY_CONFIG);
    }

    // Chart 4: Delay reasons by month (Stacked)
    if (document.getElementById('chart_dr_monthly') && data.monthly_traces) {
        const traces = ALL_CAUSES.map(cause => {
            const d = data.monthly_traces[cause] || { months: [], values: [] };
            return {
                x: d.months,
                y: d.values,
                name: cause,
                type: 'bar',
                marker: { color: CAUSE_COLORS[cause] || '#00FF88' },
                hovertemplate: `<b>${cause}</b><br>Month: %{x}<br>%{y:,.0f} min<extra></extra>`,
            };
        });
        Plotly.react('chart_dr_monthly', traces, {
            ...window.PLOTLY_DARK_LAYOUT,
            barmode: 'stack',
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Minutes' },
            legend: { orientation: 'h', y: 1.15, font: { color: '#F4FFF5', size: 10 } },
        }, window.PLOTLY_CONFIG);
    }

    // Chart 5: Delay reasons by airline (Stacked Horizontal)
    if (document.getElementById('chart_dr_airline') && data.airline_traces) {
        const airlines = data.airline_traces[ALL_CAUSES[0]]?.airlines || [];
        const traces = ALL_CAUSES.map(cause => {
            const d = data.airline_traces[cause] || { airlines: [], values: [] };
            return {
                x: d.values,
                y: d.airlines,
                name: cause,
                type: 'bar',
                orientation: 'h',
                marker: { color: CAUSE_COLORS[cause] || '#00FF88' },
                hovertemplate: `<b>${cause}</b><br>Airline: %{y}<br>%{x:,.0f} min<extra></extra>`,
            };
        });
        Plotly.react('chart_dr_airline', traces, {
            ...window.PLOTLY_DARK_LAYOUT,
            barmode: 'stack',
            margin: { t: 20, r: 25, b: 40, l: 185 },
            xaxis: { ...window.PLOTLY_DARK_LAYOUT.xaxis, title: 'Total Delay Minutes' },
            legend: { orientation: 'h', y: 1.12, font: { color: '#F4FFF5', size: 10 } },
        }, window.PLOTLY_CONFIG);
    }

    // Chart 6: Delay reasons by origin airport (Stacked Horizontal)
    if (document.getElementById('chart_dr_origin_airport') && data.origin_airport_data) {
        const op = data.origin_airport_data;
        const traces = ALL_CAUSES.map(cause => ({
            x: op.causes[cause] || [],
            y: op.airports || [],
            name: cause,
            type: 'bar',
            orientation: 'h',
            marker: { color: CAUSE_COLORS[cause] || '#00FF88' },
            hovertemplate: `<b>${cause}</b><br>Origin: %{y}<br>%{x:,.0f} min<extra></extra>`,
        }));
        Plotly.react('chart_dr_origin_airport', traces, {
            ...window.PLOTLY_DARK_LAYOUT,
            barmode: 'stack',
            margin: { t: 20, r: 20, b: 40, l: 160 },
            xaxis: { ...window.PLOTLY_DARK_LAYOUT.xaxis, title: 'Delay Minutes' },
            showlegend: false,
        }, window.PLOTLY_CONFIG);
    }

    // Chart 7: Delay reasons by destination airport (Stacked Horizontal)
    if (document.getElementById('chart_dr_dest_airport') && data.dest_airport_data) {
        const dp = data.dest_airport_data;
        const traces = ALL_CAUSES.map(cause => ({
            x: dp.causes[cause] || [],
            y: dp.airports || [],
            name: cause,
            type: 'bar',
            orientation: 'h',
            marker: { color: CAUSE_COLORS[cause] || '#00FF88' },
            hovertemplate: `<b>${cause}</b><br>Destination: %{y}<br>%{x:,.0f} min<extra></extra>`,
        }));
        Plotly.react('chart_dr_dest_airport', traces, {
            ...window.PLOTLY_DARK_LAYOUT,
            barmode: 'stack',
            margin: { t: 20, r: 20, b: 40, l: 160 },
            xaxis: { ...window.PLOTLY_DARK_LAYOUT.xaxis, title: 'Delay Minutes' },
            showlegend: false,
        }, window.PLOTLY_CONFIG);
    }
}

// -----------------------------------------------------------------------------
// Summary Table
// -----------------------------------------------------------------------------

function renderDrTable(rows) {
    const tbody = document.getElementById('drSummaryTableBody');
    if (!tbody) return;

    if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; padding: 20px; color: var(--text-muted);">No delay cause records matched.</td></tr>';
        return;
    }

    let html = '';
    rows.forEach(r => {
        html += `
            <tr>
                <td style="font-weight:700; color:#F4FFF5;">
                    <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:${CAUSE_COLORS[r.cause] || '#00FF88'}; margin-right:8px;"></span>
                    ${r.cause}
                </td>
                <td class="font-mono">${r.total_minutes.toLocaleString()} min</td>
                <td class="font-mono">${r.total_hours.toLocaleString()} hrs</td>
                <td class="font-mono">${r.affected_flights.toLocaleString()}</td>
                <td><span class="badge badge-success font-mono">${r.percentage}%</span></td>
                <td class="font-mono">${r.avg_delay_per_flight} min</td>
                <td style="color:#8EA695; font-size:0.8rem; max-width:320px; white-space:normal;">${r.primary_driver}</td>
            </tr>
        `;
    });
    tbody.innerHTML = html;
}

function clearDrCharts() {
    ['chart_dr_totals', 'chart_dr_flight_counts', 'chart_dr_pie', 'chart_dr_monthly',
     'chart_dr_airline', 'chart_dr_origin_airport', 'chart_dr_dest_airport'].forEach(id => {
        const el = document.getElementById(id);
        if (el) Plotly.purge(el);
    });
}

function showDrEmptyBanner(msg) {
    const b = document.getElementById('drEmptyBanner');
    const m = document.getElementById('drEmptyMsg');
    if (b) b.style.display = 'block';
    if (m && msg) m.textContent = msg;
}

function hideDrEmptyBanner() {
    const b = document.getElementById('drEmptyBanner');
    if (b) b.style.display = 'none';
}
