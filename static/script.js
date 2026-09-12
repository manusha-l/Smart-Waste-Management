/* ==========================================================================
   Smart Waste Classification System - Client-side JavaScript
   ==========================================================================
   Handles the drag-and-drop image upload, image preview, and form validation
   on the classification page. Everything else is handled by Flask server-side.
   ========================================================================== */

document.addEventListener("DOMContentLoaded", function () {

    // ------------------------------------------------------------------ //
    // Elements
    // ------------------------------------------------------------------ //
    var uploadZone = document.getElementById("uploadZone");
    var fileInput = document.getElementById("fileInput");
    var uploadPlaceholder = document.getElementById("uploadPlaceholder");
    var uploadPreview = document.getElementById("uploadPreview");
    var previewImg = document.getElementById("previewImg");
    var removePreviewBtn = document.getElementById("removePreview");
    var classifyBtn = document.getElementById("classifyBtn");
    var classifyForm = document.getElementById("classifyForm");

    // Only run on the classification page.
    if (!uploadZone || !fileInput) return;

    // ------------------------------------------------------------------ //
    // Allowed file types (must match app.py ALLOWED_EXTENSIONS)
    // ------------------------------------------------------------------ //
    var allowedExtensions = ["jpg", "jpeg", "png", "webp"];
    var maxFileSize = 16 * 1024 * 1024; // 16 MB

    // ------------------------------------------------------------------ //
    // Open file dialog when the upload zone is clicked
    // ------------------------------------------------------------------ //
    uploadZone.addEventListener("click", function (e) {
        // Don't trigger if the user clicked the remove button.
        if (e.target.closest(".remove-preview")) return;
        fileInput.click();
    });

    // ------------------------------------------------------------------ //
    // Handle file selection
    // ------------------------------------------------------------------ //
    fileInput.addEventListener("change", function () {
        if (fileInput.files && fileInput.files[0]) {
            handleFile(fileInput.files[0]);
        }
    });

    // ------------------------------------------------------------------ //
    // Drag and drop
    // ------------------------------------------------------------------ //
    uploadZone.addEventListener("dragover", function (e) {
        e.preventDefault();
        uploadZone.classList.add("dragover");
    });

    uploadZone.addEventListener("dragleave", function (e) {
        e.preventDefault();
        uploadZone.classList.remove("dragover");
    });

    uploadZone.addEventListener("drop", function (e) {
        e.preventDefault();
        uploadZone.classList.remove("dragover");

        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // ------------------------------------------------------------------ //
    // Process the selected/dropped file
    // ------------------------------------------------------------------ //
    function handleFile(file) {
        // Validate file type.
        var extension = file.name.split(".").pop().toLowerCase();
        if (allowedExtensions.indexOf(extension) === -1) {
            showError("Unsupported file type. Please upload a JPG, JPEG, PNG, or WEBP image.");
            resetPreview();
            return;
        }

        // Validate file size.
        if (file.size > maxFileSize) {
            showError("File is too large. Maximum upload size is 16 MB.");
            resetPreview();
            return;
        }

        // Show the image preview.
        var reader = new FileReader();
        reader.onload = function (e) {
            previewImg.src = e.target.result;
            uploadPlaceholder.style.display = "none";
            uploadPreview.style.display = "block";
            classifyBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // ------------------------------------------------------------------ //
    // Remove preview
    // ------------------------------------------------------------------ //
    if (removePreviewBtn) {
        removePreviewBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            resetPreview();
        });
    }

    function resetPreview() {
        previewImg.src = "";
        uploadPlaceholder.style.display = "block";
        uploadPreview.style.display = "none";
        fileInput.value = "";
        classifyBtn.disabled = true;
    }

    // ------------------------------------------------------------------ //
    // Show a temporary error message above the upload card
    // ------------------------------------------------------------------ //
    function showError(message) {
        // Remove any existing custom error.
        var existing = document.querySelector(".js-error");
        if (existing) existing.remove();

        var errorDiv = document.createElement("div");
        errorDiv.className = "flash-container js-error";
        errorDiv.innerHTML =
            '<div class="flash-message flash-error">' +
            '<span class="flash-icon">!</span>' +
            '<span>' + message + "</span>" +
            "</div>";

        // Insert before the upload card.
        var uploadCard = document.querySelector(".upload-card");
        uploadCard.parentNode.insertBefore(errorDiv, uploadCard);

        // Auto-remove after 5 seconds.
        setTimeout(function () {
            if (errorDiv.parentNode) errorDiv.remove();
        }, 5000);
    }

    // ------------------------------------------------------------------ //
    // Disable the classify button during form submission to prevent double submit
    // ------------------------------------------------------------------ //
    if (classifyForm) {
        classifyForm.addEventListener("submit", function () {
            if (!classifyBtn.disabled) {
                classifyBtn.disabled = true;
                classifyBtn.textContent = "Classifying...";
            }
        });
    }
});
