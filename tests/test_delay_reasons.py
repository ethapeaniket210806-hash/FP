"""
Tests for Historical Flight Delay Reasons Analysis service and 7 charts.
"""
import pytest
from src.delay_reasons_service import delay_reasons_service, DELAY_REASON_COLUMNS


class TestDelayReasonsService:
    def test_delay_reasons_service_status(self):
        assert delay_reasons_service.data_available is True
        assert delay_reasons_service.row_count > 0

    def test_filter_options(self):
        filters = delay_reasons_service.get_filter_options()
        assert len(filters["airlines"]) > 0
        assert len(filters["months"]) > 0
        assert len(filters["origin_airports"]) > 0
        assert len(filters["destination_airports"]) > 0

    def test_seven_charts_and_table_computed(self):
        data = delay_reasons_service.get_reasons_data({})
        assert data["success"] is True
        assert data["data_available"] is True
        assert data["is_empty"] is False

        # Chart 1: Total delay minutes by reason
        assert "cause_totals" in data
        assert len(data["cause_totals"]) == 5
        assert sum(data["cause_totals"]) > 0

        # Chart 2: Number of flights affected by each reason
        assert "cause_flight_counts" in data
        assert len(data["cause_flight_counts"]) == 5
        assert all(c > 0 for c in data["cause_flight_counts"])

        # Chart 3: Percentage contribution
        assert "cause_percentages" in data
        assert len(data["cause_percentages"]) == 5
        assert abs(sum(data["cause_percentages"]) - 100.0) < 1.0

        # Chart 4: Monthly traces
        assert "monthly_traces" in data
        assert len(data["monthly_traces"]) == 5

        # Chart 5: Airline traces
        assert "airline_traces" in data
        assert len(data["airline_traces"]) == 5

        # Chart 6: Origin airport data
        assert "origin_airport_data" in data
        assert len(data["origin_airport_data"]["airports"]) > 0

        # Chart 7: Destination airport data
        assert "dest_airport_data" in data
        assert len(data["dest_airport_data"]["airports"]) > 0

        # Summary Table
        assert "summary_table" in data
        assert len(data["summary_table"]) == 5
        for row in data["summary_table"]:
            assert "cause" in row
            assert "total_minutes" in row
            assert "affected_flights" in row
            assert "percentage" in row
            assert "avg_delay_per_flight" in row

    def test_delay_reasons_with_airline_filter(self):
        data = delay_reasons_service.get_reasons_data({"airline": "WN"})
        assert data["success"] is True
        assert data["is_empty"] is False
        assert data["total_rows"] > 0
