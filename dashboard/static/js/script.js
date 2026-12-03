document.addEventListener('DOMContentLoaded', function () {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    setTimeout(function () {
        const alerts = document.querySelectorAll('.alert');
        alerts.forEach(function (alert) {
            try {
                const bsAlert = new bootstrap.Alert(alert);
                bsAlert.close();
            } catch (e) {}
        });
    }, 5000);

    function handleImagePreview(input, previewContainer) {
        if (input.files && input.files[0]) {
            const files = input.files;
            previewContainer.innerHTML = '';

            for (let i = 0; i < Math.min(files.length, 6); i++) {
                const file = files[i];
                const reader = new FileReader();

                reader.onload = function (e) {
                    const col = document.createElement('div');
                    col.className = 'col-md-4 mb-3';

                    const card = document.createElement('div');
                    card.className = 'card';

                    const img = document.createElement('img');
                    img.className = 'card-img-top';
                    img.src = e.target.result;
                    img.style.height = '150px';
                    img.style.objectFit = 'cover';

                    const cardBody = document.createElement('div');
                    cardBody.className = 'card-body p-2';

                    const cardText = document.createElement('p');
                    cardText.className = 'card-text small text-center mb-0';
                    cardText.textContent = file.name.substring(0, 20) + (file.name.length > 20 ? '...' : '');

                    cardBody.appendChild(cardText);
                    card.appendChild(img);
                    card.appendChild(cardBody);
                    col.appendChild(card);
                    previewContainer.appendChild(col);
                };

                reader.readAsDataURL(file);
            }
        }
    }

    const imageInputs = document.querySelectorAll('input[type="file"][accept*="image"]');
    imageInputs.forEach(function (input) {
        input.addEventListener('change', function () {
            const previewContainer =
                document.getElementById('imagePreview') ||
                input.closest('.row')?.querySelector('.col-md-6:last-child .row');

            if (previewContainer) {
                handleImagePreview(input, previewContainer);
            }
        });
    });

    const vizSelector = document.getElementById('vizSelector');
    if (vizSelector) {
        const sections = {
            distribution: document.getElementById('distributionViz'),
            feature_space: document.getElementById('featureSpaceViz'),
            feature_comparison: document.getElementById('featureComparisonViz')
        };

        const updateViz = () => {
            Object.values(sections).forEach(section => {
                if (section) section.style.display = 'none';
            });

            const selected = sections[vizSelector.value];
            if (selected) selected.style.display = 'block';
        };

        vizSelector.addEventListener('change', updateViz);
        updateViz;
        vizSelector.dispatchEvent(new Event('change'));
    }

    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });

    const forms = document.querySelectorAll('form');
    forms.forEach(function (form) {
        form.addEventListener('submit', function (e) {
            if (!form.checkValidity()) {
                e.preventDefault();
                e.stopPropagation();
            } else {
                const submitBtn = form.querySelector('button[type="submit"]');
                if (submitBtn) {
                    submitBtn.disabled = true;
                    submitBtn.dataset.originalText = submitBtn.innerHTML;
                    submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
                }
            }
            form.classList.add('was-validated');
        });
    });

    const activeTab = localStorage.getItem('activeTab');
    if (activeTab) {
        const tab = document.querySelector(`[data-bs-target="${activeTab}"]`);
        if (tab) {
            new bootstrap.Tab(tab).show();
        }
    }

    document.querySelectorAll('[data-bs-toggle="tab"]').forEach(function (tab) {
        tab.addEventListener('shown.bs.tab', function (e) {
            localStorage.setItem('activeTab', e.target.getAttribute('data-bs-target'));
        });
    });

    const classificationResults = document.querySelectorAll('.classification-result');
    classificationResults.forEach(function (result, index) {
        setTimeout(function () {
            result.style.opacity = '0';
            result.style.transform = 'translateY(20px)';
            result.style.transition = 'opacity 0.5s, transform 0.5s';

            setTimeout(function () {
                result.style.opacity = '1';
                result.style.transform = 'translateY(0)';
            }, 100);
        }, index * 180);
    });

    function animateCounter(element, target, duration = 900) {
        if (!element) return;

        const start = 0;
        const increment = target / (duration / 16);
        let current = start;

        const timer = setInterval(function () {
            current += increment;
            if (current >= target) {
                element.textContent = Number.isInteger(target) ? target : target.toFixed(1);
                clearInterval(timer);
            } else {
                element.textContent = Number.isInteger(target) ? Math.floor(current) : current.toFixed(1);
            }
        }, 16);
    }

    const statNumbers = document.querySelectorAll('.overview-stat-card h3');
    statNumbers.forEach(function (element) {
        const target = parseFloat(element.textContent.replace(/,/g, ''));
        if (!isNaN(target)) {
            element.textContent = '0';
            animateCounter(element, target);
        }
    });

    window.showLoading = function (element) {
        if (element) element.classList.add('loading');
    };

    window.hideLoading = function (element) {
        if (element) element.classList.remove('loading');
    };

    window.handleFetchError = function (error) {
        console.error('Fetch error:', error);
        const alert = document.createElement('div');
        alert.className = 'alert alert-danger alert-dismissible fade show';
        alert.innerHTML = `
            <i class="fas fa-exclamation-triangle me-2"></i>
            An error occurred while processing your request. Please try again.
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        document.querySelector('.main-content-area')?.prepend(alert);
    };

    document.addEventListener('keydown', function (e) {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            const activeForm = document.activeElement.closest('form');
            if (activeForm) {
                const submitBtn = activeForm.querySelector('button[type="submit"]');
                if (submitBtn) submitBtn.click();
            }
        }

        if (e.key === 'Escape') {
            const modals = document.querySelectorAll('.modal.show');
            modals.forEach(function (modal) {
                const instance = bootstrap.Modal.getInstance(modal);
                if (instance) instance.hide();
            });
        }
    });

    window.printReport = function () {
        window.print();
    };

    window.exportData = function (format) {
        alert(`Export functionality for ${format} will be implemented soon!`);
    };

    console.log('Banana Disease Detection Dashboard loaded successfully!');
});