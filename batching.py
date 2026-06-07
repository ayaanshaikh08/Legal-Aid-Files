from typing import Generator, Iterator, List, TypeVar

T = TypeVar("T")


def batch_iterator(
    items: Iterator[T],
    batch_size: int,
) -> Generator[List[T], None, None]:
    batch: List[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def split_into_batches(
    items: List[T],
    batch_size: int,
) -> Generator[List[T], None, None]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
