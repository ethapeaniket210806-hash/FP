/**
 * Power BI-style Interactive Dashboard Controller.
 * Manages multi-dimensional filtering, dynamic KPI cards,
 * 8 responsive Plotly charts, and real-time carrier summary tables.
 */

let currentFilters = {
    airline: 'ALL',
    month: 'ALL',
    day_of_week: 'ALL',
    origin_airport: 'ALL',
    destination_airport: 'ALL',
    delay_status: 'ALL',
};

document.addEventListener('DOMContentLoaded', () => {
    const btnApply = document.getElementById('btnApplyFilters');
    const btnReset = document.getElementById('btnResetFilters');

    if (btnApply) {
        btnApply.addEventListener('click', () => {
            currentFilters = gatherDashboardFilters();
            fetchAndRenderDashboard();
        });
    }

    if (btnReset) {
        btnReset.addEventListener('click', () => {
            ['filterAirline', 'filterMonth', 'filterDayOfWeek', 'filterOrigin', 'filterDest', 'filterDelayStatus'].forEach(id => {
                const el = document.getElementById(id);
                if (el) el.value = 'ALL';
            });
            currentFilters = {
                airline: 'ALL',
                month: 'ALL',
                day_of_week: 'ALL',
                origin_airport: 'ALL',
                destination_airport: 'ALL',
                delay_status: 'ALL',
            };
            fetchAndRenderDashboard();
        });
    }

    // Auto-fetch on initial page load
    fetchAndRenderDashboard();
});

function gatherDashboardFilters() {
    return {
        airline:            document.getElementById('filterAirline')?.value     || 'ALL',
        month:              document.getElementById('filterMonth')?.value       || 'ALL',
        day_of_week:        document.getElementById('filterDayOfWeek')?.value   || 'ALL',
        origin_airport:     document.getElementById('filterOrigin')?.value      || 'ALL',
        destination_airport:document.getElementById('filterDest')?.value        || 'ALL',
        delay_status:       document.getElementById('filterDelayStatus')?.value || 'ALL',
    };
}

function setDashboardOverlays(active) {
    document.querySelectorAll('.chart-loading-overlay').forEach(el => {
        active ? el.classList.add('active') : el.classList.remove('active');
    });
}

async function fetchAndRenderDashboard() {
    setDashboardOverlays(true);
    try {
        const resp = await fetch('/api/dashboard/stats', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(currentFilters),
        });

        if (!resp.ok) throw new Error(`HTTP Error ${resp.status}`);
        const data = await resp.json();
        if (!data.success) throw new Error(data.error || 'Dashboard aggregation failed');

        if (data.is_empty) {
            showDashboardEmptyBanner(data.message);
            updateDashboardKPIs(null);
            clearDashboardCharts();
            renderCarrierTable([]);
            return;
        }

        hideDashboardEmptyBanner();
        updateDashboardKPIs(data.kpis);
        renderCharts(data.charts);
        renderCarrierTable(data.summary_table || []);

        const countBadge = document.getElementById('filteredCountBadge');
        if (countBadge && data.kpis) {
            countBadge.textContent = `${data.kpis.total_flights.toLocaleString()} Matching Flights`;
        }

    } catch (err) {
        console.error('Dashboard error:', err);
        if (typeof showToast === 'function') showToast(`Dashboard error: ${err.message}`, 'error');
    } finally {
        setDashboardOverlays(false);
    }
}

// -----------------------------------------------------------------------------
// KPIs Update
// -----------------------------------------------------------------------------

function updateDashboardKPIs(kpis) {
    const setText = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };

    if (!kpis) {
        ['kpiTotalFlights', 'kpiOntimeFlights', 'kpiDelayedFlights', 'kpiDelayPct'].forEach(id => setText(id, '-'));
        return;
    }

    setText('kpiTotalFlights',   kpis.total_flights.toLocaleString());
    setText('kpiOntimeFlights',  kpis.ontime_flights.toLocaleString());
    setText('kpiDelayedFlights', kpis.delayed_flights.toLocaleString());
    setText('kpiDelayPct',       `${kpis.delay_percentage.toFixed(1)}%`);

    const ontimeSub = document.getElementById('kpiOntimePct');
    if (ontimeSub) ontimeSub.textContent = `${kpis.ontime_percentage.toFixed(1)}% on-time reliability`;

    const ratioSub = document.getElementById('kpiFilterRatio');
    if (ratioSub) ratioSub.textContent = `${kpis.filter_ratio || 100}% of full dataset`;
}

// -----------------------------------------------------------------------------
// 8 Dynamic Plotly Visualizations
// -----------------------------------------------------------------------------

function renderCharts(charts) {
    if (!charts) return;

    // 1. Delay Distribution Donut
    if (charts.delay_distribution && document.getElementById('chart_delay_dist')) {
        const d = charts.delay_distribution;
        const trace = {
            labels: d.labels,
            values: d.values,
            type: 'pie',
            hole: 0.58,
            marker: { colors: d.colors, line: { color: '#050807', width: 3 } },
            textinfo: 'label+percent',
            textposition: 'outside',
            textfont: { color: '#F4FFF5', family: 'Outfit, sans-serif', size: 11 },
            hovertemplate: '<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>',
        };
        Plotly.react('chart_delay_dist', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            showlegend: false,
            margin: { t: 20, r: 20, b: 20, l: 20 },
        }, window.PLOTLY_CONFIG);
    }

    // 2. Monthly Delay Progression
    if (charts.monthly_trend && document.getElementById('chart_monthly_trend')) {
        const m = charts.monthly_trend;
        const trace = {
            x: m.months,
            y: m.delay_rates,
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#00FF88', width: 3, shape: 'spline' },
            marker: { color: '#39FF14', size: 7 },
            hovertemplate: '<b>%{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_monthly_trend', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 3. Airline-Wise Delays
    if (charts.airline_delays && document.getElementById('chart_airline_delays')) {
        const a = charts.airline_delays;
        const trace = {
            x: a.delay_rates,
            y: a.airlines,
            type: 'bar',
            orientation: 'h',
            marker: {
                color: a.delay_rates.map(r => r > 22 ? '#FF4444' : (r > 16 ? '#FFAA00' : '#00FF88')),
                line: { color: 'rgba(5,8,7,0.8)', width: 1 },
            },
            hovertemplate: '<b>%{y}</b><br>Delay Rate: %{x:.1f}%<extra></extra>',
        };
        Plotly.react('chart_airline_delays', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            margin: { t: 20, r: 20, b: 40, l: 180 },
            xaxis: { ...window.PLOTLY_DARK_LAYOUT.xaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 4. Day of Week Delays
    if (charts.day_of_week_delays && document.getElementById('chart_dow_delays')) {
        const dow = charts.day_of_week_delays;
        const trace = {
            x: dow.days,
            y: dow.delay_rates,
            type: 'bar',
            marker: {
                color: dow.delay_rates.map(r => r > 20 ? '#FFAA00' : '#123524'),
                line: { color: '#00FF88', width: 1.5 },
            },
            hovertemplate: '<b>%{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_dow_delays', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 5. Origin Airport Analysis
    if (charts.origin_delays && document.getElementById('chart_origin_delays')) {
        const o = charts.origin_delays;
        const trace = {
            x: o.airports,
            y: o.delay_rates,
            type: 'bar',
            marker: {
                color: '#123524',
                line: { color: '#00D2D3', width: 1.5 },
            },
            hovertemplate: '<b>%{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_origin_delays', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 6. Destination Airport Analysis
    if (charts.dest_delays && document.getElementById('chart_dest_delays')) {
        const dst = charts.dest_delays;
        const trace = {
            x: dst.airports,
            y: dst.delay_rates,
            type: 'bar',
            marker: {
                color: '#123524',
                line: { color: '#39FF14', width: 1.5 },
            },
            hovertemplate: '<b>%{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_dest_delays', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 7. Hourly Scheduled Departure Pattern
    if (charts.hourly_delays && document.getElementById('chart_hourly_delays')) {
        const h = charts.hourly_delays;
        const trace = {
            x: h.hours,
            y: h.delay_rates,
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(0, 255, 136, 0.1)',
            line: { color: '#00FF88', width: 2.5 },
            hovertemplate: '<b>Hour %{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_hourly_delays', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }

    // 8. Distance vs Delay Analysis
    if (charts.distance_delay && document.getElementById('chart_distance_delay')) {
        const dist = charts.distance_delay;
        const trace = {
            x: dist.bins,
            y: dist.delay_rates,
            type: 'bar',
            marker: {
                color: '#123524',
                line: { color: '#FFAA00', width: 1.5 },
            },
            hovertemplate: '<b>Distance %{x}</b><br>Delay Rate: %{y:.1f}%<extra></extra>',
        };
        Plotly.react('chart_distance_delay', [trace], {
            ...window.PLOTLY_DARK_LAYOUT,
            yaxis: { ...window.PLOTLY_DARK_LAYOUT.yaxis, title: 'Delay Rate (%)', ticksuffix: '%' },
        }, window.PLOTLY_CONFIG);
    }
}

// -----------------------------------------------------------------------------
// Carrier Punctuality & Volume Table (Power BI Grid)
// -----------------------------------------------------------------------------

function renderCarrierTable(rows) {
    const tbody = document.getElementById('carrierTableBody');
    if (!tbody) return;

    if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" style="text-align:center; padding: 20px; color: var(--text-muted);">No carrier records match current filters.</td></tr>';
        return;
    }

    let html = '';
    rows.forEach(r => {
        const delayBadgeClass = r.delay_rate > 22 ? 'badge-danger' : (r.delay_rate > 17 ? 'badge-warning' : 'badge-success');
        html += `
            <tr>
                <td class="font-mono" style="font-weight:700; color:#00FF88;">${r.carrier_code}</td>
                <td>${r.carrier_name}</td>
                <td class="font-mono">${r.total_flights.toLocaleString()}</td>
                <td class="font-mono" style="color:#FF4444;">${r.delayed_flights.toLocaleString()}</td>
                <td class="font-mono" style="color:#00FF88;">${r.ontime_flights.toLocaleString()}</td>
                <td><span class="badge ${delayBadgeClass}">${r.delay_rate}%</span></td>
                <td class="font-mono">${r.ontime_rate}%</td>
                <td class="font-mono">${r.avg_distance} mi</td>
                <td class="font-mono">${r.avg_duration} min</td>
            </tr>
        `;
    });
    tbody.innerHTML = html;
}

function clearDashboardCharts() {
    ['chart_delay_dist', 'chart_monthly_trend', 'chart_airline_delays', 'chart_dow_delays',
     'chart_origin_delays', 'chart_dest_delays', 'chart_hourly_delays', 'chart_distance_delay'].forEach(id => {
        const el = document.getElementById(id);
        if (el) Plotly.purge(el);
    });
}

function showDashboardEmptyBanner(msg) {
    const b = document.getElementById('dashboardEmptyBanner');
    const m = document.getElementById('dashboardEmptyMsg');
    if (b) b.style.display = 'block';
    if (m && msg) m.textContent = msg;
}

function hideDashboardEmptyBanner() {
    const b = document.getElementById('dashboardEmptyBanner');
    if (b) b.style.display = 'none';
}
