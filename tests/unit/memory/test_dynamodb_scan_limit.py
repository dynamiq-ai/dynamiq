"""get_all/search with a limit must return the most recent messages of the whole table.

A DynamoDB Scan has no ordering, so stopping after `limit * scan_fetch_target_multiplier`
items and then sorting returned the newest of an arbitrary subset.
"""

from unittest.mock import MagicMock, patch

from dynamiq.connections import AWS

from dynamiq.memory.backends.dynamo_db import DynamoDB


def _item(i):
    return {
        "message_id": f"m{i}",
        "role": "user",
        "content": f"msg {i}",
        "timestamp": i,
        "metadata": {"timestamp": i},
    }


def _backend(pages):
    table = MagicMock()
    with patch.object(AWS, "get_boto3_session"), patch.object(DynamoDB, "_get_or_create_table", return_value=table):
        backend = DynamoDB(connection=AWS(), table_name="t", scan_fetch_target_multiplier=1)
    responses = []
    for n, items in enumerate(pages):
        response = {"Items": items}
        if n < len(pages) - 1:
            response["LastEvaluatedKey"] = {"message_id": f"page{n}"}
        responses.append(response)
    table.scan.side_effect = responses
    return backend, table


def test_get_all_with_limit_returns_newest_across_all_pages():
    # Newest items sit on the last scan page, beyond limit * multiplier.
    pages = [[_item(i) for i in range(0, 3)], [_item(i) for i in range(3, 6)], [_item(i) for i in range(6, 9)]]
    backend, table = _backend(pages)

    result = backend.get_all(limit=2)

    assert [m.content for m in result] == ["msg 7", "msg 8"]
    assert table.scan.call_count == 3
    start_keys = [call.kwargs.get("ExclusiveStartKey") for call in table.scan.call_args_list]
    assert start_keys == [None, {"message_id": "page0"}, {"message_id": "page1"}]
