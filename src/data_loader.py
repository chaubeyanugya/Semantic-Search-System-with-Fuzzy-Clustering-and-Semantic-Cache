from sklearn.datasets import fetch_20newsgroups


def load_dataset():
    """
    Load the 20 Newsgroups dataset.

    Remove headers, footers, and quotes because they contain
    metadata (email signatures, reply chains) that do not
    represent the semantic topic of the document.
    """

    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes")
    )

    documents = dataset.data

    # remove extremely short documents
    documents = [doc for doc in documents if len(doc) > 50]

    return documents