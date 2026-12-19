use broker::AlpacaBroker;
use domain::broker::Broker;
use domain::cash::CashKind;
use wiremock::matchers::{
    body_partial_json, header, method, path, query_param, query_param_is_missing,
};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn test_broker(server: &MockServer) -> AlpacaBroker {
    AlpacaBroker::with_hosts(
        "test-key".to_string(),
        "test-secret".to_string(),
        server.uri(),
        server.uri(),
    )
}

#[tokio::test]
async fn get_account_parses_string_numbers() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/account"))
        .and(header("APCA-API-KEY-ID", "test-key"))
        .and(header("APCA-API-SECRET-KEY", "test-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "equity": "100000.50",
            "buying_power": "5000.25",
            "cash": "95000.00"
        })))
        .mount(&server)
        .await;

    let account = test_broker(&server).get_account().await.unwrap();
    assert_eq!(account.equity, 100000.50);
    assert_eq!(account.buying_power, 5000.25);
    assert_eq!(account.cash, 95000.00);
}

#[tokio::test]
async fn get_positions_maps_fields() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/positions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            { "symbol": "CCC", "qty": "25.5", "current_price": "400.10" },
            { "symbol": "SAFE", "qty": "100", "current_price": "100.00" }
        ])))
        .mount(&server)
        .await;

    let positions = test_broker(&server).get_positions().await.unwrap();
    assert_eq!(positions.len(), 2);
    assert_eq!(positions[0].symbol, "CCC");
    assert_eq!(positions[0].quantity, 25.5);
    assert_eq!(positions[0].current_price, 400.10);
}

#[tokio::test]
async fn buy_order_trims_notional_half_up_and_sends_day_market_order() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/orders"))
        .and(body_partial_json(serde_json::json!({
            "symbol": "CCC",
            "notional": "1234.57",
            "side": "buy",
            "type": "market",
            "time_in_force": "day"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "abc123", "status": "accepted"
        })))
        .expect(1)
        .mount(&server)
        .await;

    // 1234.565 rounds HALF_UP to 1234.57
    let client_order_id = test_broker(&server)
        .place_market_buy("CCC", 1234.565)
        .await
        .unwrap();
    assert!(!client_order_id.is_empty());
}

#[tokio::test]
async fn sell_order_sends_sell_side_with_client_order_id() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/orders"))
        .and(body_partial_json(serde_json::json!({
            "symbol": "DDD",
            "notional": "500.00",
            "side": "sell"
        })))
        .respond_with(move |req: &Request| {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let coid = body["client_order_id"].as_str().unwrap();
            assert!(
                uuid::Uuid::parse_str(coid).is_ok(),
                "client_order_id must be a UUID"
            );
            ResponseTemplate::new(200)
                .set_body_json(serde_json::json!({ "id": "x", "status": "accepted" }))
        })
        .expect(1)
        .mount(&server)
        .await;

    test_broker(&server)
        .place_market_sell("DDD", 500.0)
        .await
        .unwrap();
}

#[tokio::test]
async fn order_error_surfaces_status_and_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/orders"))
        .respond_with(
            ResponseTemplate::new(403)
                .set_body_string(r#"{"message":"insufficient buying power"}"#),
        )
        .mount(&server)
        .await;

    let err = test_broker(&server)
        .place_market_buy("CCC", 10.0)
        .await
        .unwrap_err();
    let message = err.to_string();
    assert!(message.contains("403"), "{message}");
    assert!(message.contains("insufficient buying power"), "{message}");
}

#[tokio::test]
async fn liquidate_calls_delete_on_position() {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path("/v2/positions/CCC"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "x", "status": "accepted"
        })))
        .expect(1)
        .mount(&server)
        .await;

    test_broker(&server)
        .liquidate_position("CCC")
        .await
        .unwrap();
}

#[tokio::test]
async fn cash_movements_sign_every_kind_and_skip_cancelled_transfers() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/account/activities"))
        .and(query_param("after", "2026-06-11T00:00:00-05:00"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            { "id": "a", "activity_type": "CSD", "net_amount": "2500.00", "date": "2026-06-11",
              "created_at": "2026-06-11T15:00:00Z", "status": "executed" },
            { "id": "b", "activity_type": "CSW", "net_amount": "99.00", "date": "2026-06-11",
              "created_at": "2026-06-12T16:00:00Z" },
            { "id": "c", "activity_type": "CSW", "net_amount": "-5000.00", "date": "2026-06-12",
              "created_at": "2026-06-12T17:00:00Z", "status": "canceled" },
            { "id": "d", "activity_type": "FILL", "side": "buy", "qty": "2", "price": "10.5",
              "symbol": "AAA", "transaction_time": "2026-06-12T19:59:00Z" },
            { "id": "e", "activity_type": "FILL", "side": "sell", "qty": "3", "price": "10",
              "symbol": "AAA", "transaction_time": "2026-06-12T19:59:01Z" },
            { "id": "f", "activity_type": "FEE", "net_amount": "-0.05", "date": "2026-06-12",
              "created_at": "2026-06-13T01:22:00Z", "status": "executed" },
            { "id": "g", "activity_type": "DIV", "net_amount": "12.5", "date": "2026-06-12",
              "created_at": "2026-06-12T18:00:00Z", "status": "executed" }
        ])))
        .mount(&server)
        .await;

    let movements = test_broker(&server)
        .get_cash_movements("2026-06-11")
        .await
        .unwrap();
    let read: Vec<(CashKind, &str, f64)> = movements
        .iter()
        .map(|m| (m.kind, m.day.as_str(), m.amount))
        .collect();
    assert_eq!(
        read,
        vec![
            (CashKind::Transfer, "2026-06-11", 2500.0),
            // Money out whichever sign the broker reports it with.
            (CashKind::Transfer, "2026-06-11", -99.0),
            (CashKind::Trade, "2026-06-12", -21.0),
            (CashKind::Trade, "2026-06-12", 30.0),
            (CashKind::Fee, "2026-06-12", -0.05),
            (CashKind::Other, "2026-06-12", 12.5),
        ]
    );
    assert_eq!(movements[1].booked_at, "2026-06-12T16:00:00Z");
}

#[tokio::test]
async fn transfers_are_asked_for_by_type_with_no_start_date() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/account/activities"))
        .and(query_param("activity_types", "CSD,CSW"))
        .and(query_param_is_missing("after"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            { "id": "a", "activity_type": "CSD", "net_amount": "2500", "date": "2026-02-02",
              "created_at": "2026-02-02T15:00:00Z", "status": "executed" },
            { "id": "b", "activity_type": "CSW", "net_amount": "-7985", "date": "2026-03-16",
              "created_at": "2026-03-16T20:05:00Z", "status": "executed" }
        ])))
        .mount(&server)
        .await;
    let transfers = test_broker(&server).get_transfers().await.unwrap();
    let amounts: Vec<f64> = transfers.iter().map(|t| t.amount).collect();
    assert_eq!(amounts, [2500.0, -7985.0]);
}

#[tokio::test]
async fn an_unreadable_cash_movement_is_an_error() {
    // Skipping it would leave a gap that reads as a withdrawal.
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/account/activities"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            { "id": "a", "activity_type": "DIV", "date": "2026-06-11" }
        ])))
        .mount(&server)
        .await;
    assert!(test_broker(&server)
        .get_cash_movements("2026-06-11")
        .await
        .is_err());
}

#[tokio::test]
async fn close_hours_maps_calendar_dates_with_fixed_offset_quirk() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/calendar"))
        .and(query_param("start", "2026-05-28T00:00:00-05:00"))
        .and(query_param("end", "2026-06-11T00:00:00-05:00"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            { "date": "2026-06-10", "open": "09:30", "close": "16:00" },
            { "date": "2026-06-11", "open": "09:30", "close": "13:00" }
        ])))
        .mount(&server)
        .await;

    let hours = test_broker(&server)
        .get_close_hours("2026-05-28", "2026-06-11")
        .await
        .unwrap();
    assert_eq!(hours.get("2026-06-10").map(String::as_str), Some("16:00"));
    assert_eq!(hours.get("2026-06-11").map(String::as_str), Some("13:00"));
}

#[tokio::test]
async fn daily_bars_request_shape_and_descending_order() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/stocks/bars"))
        .and(query_param("symbols", "CCC"))
        .and(query_param("timeframe", "1Day"))
        .and(query_param("adjustment", "all"))
        .and(query_param("sort", "desc"))
        .and(query_param("start", "2026-01-02T00:00:00-05:00"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "bars": {
                "CCC": [
                    { "t": "2026-06-10T04:00:00Z", "o": 1.0, "h": 502.0, "l": 498.0, "c": 500.0, "v": 1 },
                    { "t": "2026-06-11T04:00:00Z", "o": 1.0, "h": 505.0, "l": 499.0, "c": 504.0, "v": 1 }
                ]
            },
            "next_page_token": null
        })))
        .mount(&server)
        .await;

    let bars = test_broker(&server)
        .get_daily_bars(&["CCC".to_string()], Some("2026-01-02"), None)
        .await
        .unwrap();

    let ccc = &bars["CCC"];
    assert_eq!(ccc.len(), 2);
    // Sorted descending: most recent first, date-only timestamps.
    assert_eq!(ccc[0].timestamp, "2026-06-11");
    assert_eq!(ccc[0].close, 504.0);
    assert_eq!(ccc[0].high, 505.0);
    assert_eq!(ccc[0].low, 499.0);
    assert_eq!(ccc[1].timestamp, "2026-06-10");
}

#[tokio::test]
async fn intraday_bars_keep_time_use_iex_and_ascend() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/stocks/bars"))
        .and(query_param("symbols", "CCC"))
        .and(query_param("timeframe", "5Min"))
        .and(query_param("sort", "asc"))
        // The free plan serves intraday off IEX; the daily path sends no feed.
        .and(query_param("feed", "iex"))
        .and(query_param("start", "2026-06-11T13:30:00Z"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "bars": {
                "CCC": [
                    { "t": "2026-06-11T13:35:00Z", "o": 1.0, "h": 502.0, "l": 498.0, "c": 500.0, "v": 1 },
                    { "t": "2026-06-11T13:30:00Z", "o": 1.0, "h": 501.0, "l": 497.0, "c": 499.0, "v": 1 }
                ]
            },
            "next_page_token": null
        })))
        .mount(&server)
        .await;

    let bars = test_broker(&server)
        .get_intraday_bars(&["CCC".to_string()], "5Min", "2026-06-11T13:30:00Z", None)
        .await
        .unwrap();

    let ccc = &bars["CCC"];
    assert_eq!(ccc.len(), 2);
    // Ascending by time, and the full RFC3339 timestamp is preserved (not the
    // date-only form the daily bars use).
    assert_eq!(ccc[0].timestamp, "2026-06-11T13:30:00Z");
    assert_eq!(ccc[0].close, 499.0);
    assert_eq!(ccc[1].timestamp, "2026-06-11T13:35:00Z");
    assert_eq!(ccc[1].close, 500.0);
}

#[tokio::test]
async fn daily_bars_follows_pagination() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v2/stocks/bars"))
        .and(query_param("page_token", "page2"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "bars": {
                "CCC": [
                    { "t": "2026-06-09T04:00:00Z", "o": 1.0, "h": 1.0, "l": 1.0, "c": 495.0, "v": 1 }
                ]
            },
            "next_page_token": null
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v2/stocks/bars"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "bars": {
                "CCC": [
                    { "t": "2026-06-10T04:00:00Z", "o": 1.0, "h": 1.0, "l": 1.0, "c": 500.0, "v": 1 }
                ]
            },
            "next_page_token": "page2"
        })))
        .mount(&server)
        .await;

    let bars = test_broker(&server)
        .get_daily_bars(&["CCC".to_string()], Some("2026-01-02"), None)
        .await
        .unwrap();

    let ccc = &bars["CCC"];
    assert_eq!(ccc.len(), 2);
    assert_eq!(ccc[0].timestamp, "2026-06-10");
    assert_eq!(ccc[1].timestamp, "2026-06-09");
}

#[tokio::test]
async fn fetch_bars_concurrently_collects_each_symbol() {
    let server = MockServer::start().await;
    for (symbol, close) in [("CCC", 500.0), ("DDD", 400.0)] {
        Mock::given(method("GET"))
            .and(path("/v2/stocks/bars"))
            .and(query_param("symbols", symbol))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bars": {
                    symbol: [
                        { "t": "2026-06-10T04:00:00Z", "o": 1.0, "h": 1.0, "l": 1.0, "c": close, "v": 1 }
                    ]
                },
                "next_page_token": null
            })))
            .mount(&server)
            .await;
    }

    let broker = test_broker(&server);
    let bars = broker::fetch_bars_concurrently(&broker, &["CCC".to_string(), "DDD".to_string()])
        .await
        .unwrap();
    assert_eq!(bars["CCC"][0].close, 500.0);
    assert_eq!(bars["DDD"][0].close, 400.0);
}
