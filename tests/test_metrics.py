import numpy as np

from screw_fewshot.metrics import compute_prototypes, evaluate_leave_one_out, evaluate_train_test


def test_compute_prototypes_normalizes_class_means():
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    labels = np.array([0, 0, 1, 1])
    prototypes, class_ids = compute_prototypes(embeddings, labels)

    assert class_ids.tolist() == [0, 1]
    assert prototypes.shape == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(prototypes, axis=1), [1.0, 1.0])


def test_leave_one_out_separable_embeddings_are_correct():
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.05, 0.95],
        ]
    )
    labels = np.array([0, 0, 1, 1])
    result = evaluate_leave_one_out(embeddings, labels, ["a", "b"])

    assert result.accuracy == 1.0
    assert result.confusion_matrix.tolist() == [[2, 0], [0, 2]]


def test_train_test_prototype_evaluation_uses_train_prototypes():
    train_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    train_labels = np.array([0, 0, 1, 1])
    test_embeddings = np.array([[0.95, 0.05], [0.05, 0.95]])
    test_labels = np.array([0, 1])

    result = evaluate_train_test(
        train_embeddings,
        train_labels,
        test_embeddings,
        test_labels,
        ["a", "b"],
    )

    assert result.accuracy == 1.0
    assert result.confusion_matrix.tolist() == [[1, 0], [0, 1]]
